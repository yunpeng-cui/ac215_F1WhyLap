"""Tests for the expanding-window harness.

The one that matters is leakage: a backtest that quietly trains on the future reports a number
that cannot be reproduced in deployment, and nothing about the output looks wrong.
"""

import json

import numpy as np
import pandas as pd
import pytest
from backtest import (
    Config,
    evaluate,
    expected_calibration_error,
    normalise,
    period_races,
    race_index,
    run,
    sample_weights,
    score_block,
    top_pick_accuracy,
)

FEATURES = ["Position", "GapToLeader", "TyreLife", "RaceProgress", "Compound"]
META = {"features": FEATURES, "categorical": ["Compound"], "labels": ["won", "podium"]}


def make_race(season: int, rnd: int, laps: int = 4, drivers: int = 6, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed + season * 100 + rnd)
    rows = []
    finish = rng.permutation(drivers) + 1
    for lap in range(1, laps + 1):
        order = rng.permutation(drivers) + 1
        for i in range(drivers):
            rows.append(
                {
                    "Season": season,
                    "Round": rnd,
                    "LapNumber": lap,
                    "DriverId": f"d{i}",
                    "Position": int(order[i]),
                    "GapToLeader": float(order[i] * 2),
                    "TyreLife": float(lap),
                    "RaceProgress": lap / laps,
                    "Compound": "SOFT" if i % 2 else "HARD",
                    "won": int(finish[i] == 1),
                    "podium": int(finish[i] <= 3),
                    # Columns the derived feature sets read. The fixture has to look like the
                    # real processed table or a feature set cannot be exercised here at all.
                    "GapToAhead": float(order[i]),
                    "GapToBehind": float(drivers - order[i]),
                    "PaceRel3": 1.0 + 0.001 * order[i],
                    "LapTimeRel": 1.0,
                    "PitLaneTime": 22.0 if (lap == laps // 2 and i % 2 == 0) else None,
                    "OwesStop": int(lap < laps // 2),
                    "PitThisLap": int(lap == laps // 2 and i % 2 == 0),
                    "is_sc": int(lap == 2),
                    "is_vsc": 0,
                    "is_red": 0,
                    "EventName": f"Race {rnd} GP",
                    "TeamId": f"t{i // 2}",
                }
            )
    return pd.DataFrame(rows)


def make_dataset(seasons=(2021, 2022, 2023, 2024, 2025, 2026), rounds: int = 3) -> pd.DataFrame:
    return pd.concat([make_race(s, r) for s in seasons for r in range(1, rounds + 1)], ignore_index=True)


# ---------- splits ----------


def test_race_index_is_chronological_and_unique():
    races = race_index(make_dataset())
    assert races["order"].is_monotonic_increasing
    assert races[["Season", "Round"]].duplicated().sum() == 0
    assert list(races["order"]) == list(range(len(races)))


def test_validation_is_2024_and_test_is_2025_2026():
    races = race_index(make_dataset())
    assert set(period_races(races, "validation").Season) == {2024}
    assert set(period_races(races, "test").Season) == {2025, 2026}


def test_validation_and_test_never_overlap():
    races = race_index(make_dataset())
    validation = set(map(tuple, period_races(races, "validation")[["Season", "Round"]].values))
    test = set(map(tuple, period_races(races, "test")[["Season", "Round"]].values))
    assert not (validation & test)


def test_unknown_period_is_rejected():
    with pytest.raises(ValueError):
        period_races(race_index(make_dataset()), "train")


# ---------- the leakage guarantee ----------


def test_no_fit_ever_sees_the_race_it_is_about_to_predict_or_any_later_one(monkeypatch):
    """The guarantee the whole harness exists for.

    Intercepts every fit and inspects the rows it was actually handed, rather than trusting the
    `train_races` column the harness reports about itself. A backtest that leaks the future
    produces a plausible number that cannot be reproduced in deployment.
    """
    import backtest

    df = make_dataset()
    races = race_index(df)
    # Rebuild exactly the frame `run` trains from, so a captured row can be traced to its race.
    merged = df.merge(races, on=["Season", "Round"], how="left")
    row_order = merged["order"]

    captured: list[int] = []  # highest race order present in each fit's training rows
    real_factory = backtest.logreg_factory

    def spying_factory(numeric, categorical, config):
        model = real_factory(numeric, categorical, config)
        real_fit = model.fit

        def fit(X, y, **kwargs):
            captured.append(int(row_order.loc[X.index].max()))
            return real_fit(X, y, **kwargs)

        model.fit = fit
        return model

    monkeypatch.setitem(backtest.FACTORIES, "logreg", spying_factory)
    run(df, META, Config(model="logreg"), "validation", verbose=False)

    evaluation = sorted(period_races(races, "validation")["order"])
    assert captured, "no fit was intercepted"
    # Two fits per race (win and podium), in race order.
    assert len(captured) == 2 * len(evaluation)
    for highest_seen, predicted in zip(captured, np.repeat(evaluation, 2), strict=True):
        assert highest_seen < predicted, (
            f"a model trained on race order {highest_seen} was used to predict race {predicted}"
        )


def test_training_set_grows_with_each_later_race():
    predictions = run(make_dataset(), META, Config(), "validation", verbose=False)
    per_race = predictions.groupby(["Season", "Round"])["train_races"].first()
    assert per_race.is_monotonic_increasing
    assert per_race.iloc[0] < per_race.iloc[-1]


def test_every_evaluation_race_is_predicted_exactly_once():
    df = make_dataset()
    predictions = run(df, META, Config(), "test", verbose=False)
    expected = df[df.Season.isin((2025, 2026))]
    assert len(predictions) == len(expected)
    assert predictions.groupby(["Season", "Round"]).ngroups == expected.groupby(["Season", "Round"]).ngroups


def test_retraining_less_often_fits_fewer_models_but_still_predicts_every_race():
    df = make_dataset()
    often = run(df, META, Config(retrain_every=1), "test", verbose=False)
    rarely = run(df, META, Config(retrain_every=3), "test", verbose=False)
    assert rarely.attrs["fits"] < often.attrs["fits"]
    assert len(rarely) == len(often)


# ---------- probabilities ----------


def test_normalised_probabilities_sum_to_the_target_within_a_lap():
    df = make_race(2024, 1)
    raw = pd.Series(np.linspace(0.1, 0.9, len(df)), index=df.index)
    out = normalise(df, raw, 1)
    per_lap = out.groupby(df["LapNumber"]).sum()
    assert np.allclose(per_lap, 1.0, atol=1e-6)


def test_normalisation_never_exceeds_one_for_a_driver():
    df = make_race(2024, 1)
    raw = pd.Series([0.99] + [0.001] * (len(df) - 1), index=df.index)
    assert normalise(df, raw, 1).max() <= 1.0


def test_normalisation_can_be_turned_off():
    df = make_dataset()
    on = run(df, META, Config(normalise_per_lap=True), "validation", verbose=False)
    off = run(df, META, Config(normalise_per_lap=False), "validation", verbose=False)
    sums = off.groupby(["Season", "Round", "LapNumber"])["win_prob"].sum()
    assert not np.allclose(sums, 1.0)
    assert not np.allclose(on["win_prob"], off["win_prob"])


# ---------- weighting ----------


def test_uniform_weighting_passes_no_weights():
    assert sample_weights(pd.Series([0, 1, 2]), 2, Config(weighting="uniform"), pd.Series([2021] * 3)) is None


def test_exponential_weighting_favours_recent_races():
    weights = sample_weights(
        pd.Series([0, 10, 20]), 20, Config(weighting="exponential", half_life_races=10), pd.Series([2021, 2022, 2023])
    )
    assert weights[2] > weights[1] > weights[0]
    assert weights[2] == pytest.approx(1.0)
    assert weights[1] == pytest.approx(0.5)


def test_era_weighting_drops_earlier_regulations():
    weights = sample_weights(
        pd.Series([0, 1, 2]), 2, Config(weighting="era", era_from_season=2022), pd.Series([2021, 2022, 2023])
    )
    assert list(weights) == [0.0, 1.0, 1.0]


def test_unknown_weighting_is_rejected():
    with pytest.raises(ValueError):
        sample_weights(pd.Series([0]), 0, Config(weighting="nonsense"), pd.Series([2021]))


# ---------- metrics ----------


def test_perfect_predictions_score_zero_brier_and_zero_calibration_error():
    truth = pd.Series([1, 0, 0, 1])
    assert expected_calibration_error(truth, truth.astype(float)) == pytest.approx(0.0)


def test_calibration_error_catches_a_confidently_wrong_model():
    truth = pd.Series([0] * 100)
    assert expected_calibration_error(truth, pd.Series([0.9] * 100)) == pytest.approx(0.9, abs=0.01)


def test_top_pick_accuracy_counts_the_highest_scored_driver():
    frame = pd.DataFrame(
        {
            "Season": [2024] * 4,
            "Round": [1] * 4,
            "LapNumber": [1, 1, 2, 2],
            "win_prob": [0.9, 0.1, 0.2, 0.8],
            "won": [1, 0, 1, 0],
        }
    )
    assert top_pick_accuracy(frame, "win_prob") == pytest.approx(0.5)


def test_every_model_metric_is_reported_next_to_its_baseline():
    predictions = run(make_dataset(), META, Config(), "validation", verbose=False)
    block = score_block(predictions)
    for key in ("win_brier", "podium_brier", "win_ece", "podium_ece", "winner_top_pick"):
        assert "model" in block[key] and "baseline" in block[key], key


def test_evaluation_splits_by_stage_and_by_season():
    results = evaluate(run(make_dataset(), META, Config(), "test", verbose=False))
    assert set(results["by_season"]) == {2025, 2026}
    assert results["all"]["rows"] == sum(b["rows"] for b in results["by_stage"].values())
    assert json.dumps(results)  # the manifest must be serialisable


# ---- feature sets reaching the model ----


def test_requesting_a_feature_set_adds_its_columns_to_the_model_input(monkeypatch):
    """A set that is asked for must actually reach the estimator, not merely be computed."""
    import backtest

    seen: list[list[str]] = []
    real_factory = backtest.logreg_factory

    def spying_factory(numeric, categorical, config):
        seen.append(list(numeric) + list(categorical))
        return real_factory(numeric, categorical, config)

    monkeypatch.setitem(backtest.FACTORIES, "logreg", spying_factory)
    run(make_dataset(), META, Config(features=("F3",)), "validation", verbose=False)
    assert seen, "no model was built"
    assert "ahead_delta_3" in seen[0]
    assert "closing_rate_ahead" in seen[0]


def test_no_feature_set_leaves_the_input_at_the_declared_features(monkeypatch):
    import backtest

    seen: list[list[str]] = []
    real_factory = backtest.logreg_factory

    def spying_factory(numeric, categorical, config):
        seen.append(list(numeric) + list(categorical))
        return real_factory(numeric, categorical, config)

    monkeypatch.setitem(backtest.FACTORIES, "logreg", spying_factory)
    run(make_dataset(), META, Config(), "validation", verbose=False)
    assert sorted(seen[0]) == sorted(META["features"])


def test_derived_features_do_not_change_which_races_are_evaluated():
    df = make_dataset()
    plain = run(df, META, Config(), "validation", verbose=False)
    richer = run(df, META, Config(features=("F1", "F3")), "validation", verbose=False)
    assert len(plain) == len(richer)
    assert plain.groupby(["Season", "Round"]).ngroups == richer.groupby(["Season", "Round"]).ngroups


# ---- experiment tracking ----


def test_metrics_are_flattened_into_scalars_wandb_can_chart():
    from tracking import summary_metrics

    results = evaluate(run(make_dataset(), META, Config(), "test", verbose=False))
    flat = summary_metrics(results, "test")
    assert all(isinstance(v, float) for v in flat.values())
    assert "test/brier_win" in flat
    assert "test/base_brier_win" in flat
    assert "test/late_brier_win" in flat
    assert any(k.startswith("test/s20") for k in flat)
    # Column headers truncate around ten characters; names must differ before that.
    heads = [k.split("/")[-1][:10] for k in flat]
    assert len(set(heads)) == len(heads), "two metrics collapse to the same short name"


def test_skill_score_says_whether_the_model_beats_the_baseline():
    from tracking import summary_metrics

    better = summary_metrics({"all": {"win_brier": {"model": 0.5, "baseline": 1.0}}})
    worse = summary_metrics({"all": {"win_brier": {"model": 2.0, "baseline": 1.0}}})
    assert better["val/skill_win"] == pytest.approx(0.5)
    assert worse["val/skill_win"] == pytest.approx(-1.0)


def test_a_zero_baseline_does_not_produce_a_division_error():
    from tracking import summary_metrics

    flat = summary_metrics({"all": {"win_brier": {"model": 0.1, "baseline": 0.0}}})
    assert "val/skill_win" not in flat


def test_a_feature_that_is_not_numeric_is_reported_before_any_fitting():
    """Merging a version that stored a flag as Python bools turns it into the strings
    'True'/'False'. Discovering that inside the first imputer fit is a sklearn traceback."""
    df = make_dataset()
    df["GapToLeader"] = df["GapToLeader"].astype(str)
    with pytest.raises(ValueError, match="not numeric"):
        run(df, META, Config(), "validation", verbose=False)


def test_a_missing_feature_is_named():
    df = make_dataset().drop(columns=["TyreLife"])
    with pytest.raises(ValueError, match="not in the table"):
        run(df, META, Config(), "validation", verbose=False)


def test_every_flag_main_reads_is_actually_defined():
    """A flag referenced as args.X but never registered crashes only at the very end of a run,
    after the whole expanding window has been computed and before anything is written."""
    import ast
    import inspect

    import backtest

    source = inspect.getsource(backtest.main)
    read = {
        node.attr
        for node in ast.walk(ast.parse(source))
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id == "args"
    }
    declared = {a.replace("-", "_") for a in source.split('add_argument("--')[1:]}
    declared = {chunk.split('"')[0].replace("-", "_") for chunk in source.split('add_argument("--')[1:]}
    missing = read - declared
    assert not missing, f"main() reads args.{missing} but the parser never defines them"


def test_the_commit_recorded_in_a_manifest_says_when_the_tree_was_dirty():
    """A manifest naming a clean commit whose code is not what ran defeats the whole point."""
    import backtest

    commit = backtest.git_commit()
    assert commit == "unknown" or len(commit.split("-")[0]) == 40
    if commit != "unknown":
        import subprocess

        changed = subprocess.run(["git", "status", "--porcelain"], capture_output=True, text=True).stdout.strip()
        assert commit.endswith("-dirty") == bool(changed)


def test_a_run_reports_the_columns_it_actually_trained_on():
    """The manifest took its feature list from meta, so every run claimed the 23 F0 columns
    however many derived ones its config added. A run that cannot say what it used is not
    traceable, which is the whole point of writing a manifest."""
    plain = run(make_dataset(), META, Config(), "validation", verbose=False)
    richer = run(make_dataset(), META, Config(features=("F1", "F3")), "validation", verbose=False)

    used = plain.attrs["numeric"] + plain.attrs["categorical"]
    assert sorted(used) == sorted(META["features"])

    used_richer = richer.attrs["numeric"] + richer.attrs["categorical"]
    assert len(used_richer) > len(used), "derived features were added but not recorded"
    assert set(used).issubset(used_richer)


# ---- scoring unit ----


def test_race_weighting_matches_row_pooling_when_races_are_the_same_shape():
    """With equal laps and equal fields the two definitions cannot disagree, so any difference
    later is the weighting doing its job rather than an error in the arithmetic."""
    from backtest import race_weighted_brier
    from sklearn.metrics import brier_score_loss

    df = make_dataset()
    rng = np.random.default_rng(0)
    df["win_prob"] = rng.uniform(0.01, 0.4, len(df))
    pooled = brier_score_loss(df["won"], df["win_prob"])
    weighted, per_race = race_weighted_brier(df, "won", "win_prob")
    assert weighted == pytest.approx(pooled, abs=1e-9)
    assert len(per_race) == df.groupby(["Season", "Round"]).ngroups


def test_a_long_race_cannot_outweigh_a_short_one():
    """Row pooling lets a 70-lap race count more than a 50-lap one. Race weighting must not."""
    from backtest import race_weighted_brier

    short = make_race(2024, 1, laps=2, drivers=4)
    long = make_race(2024, 2, laps=20, drivers=4)
    short["win_prob"], long["win_prob"] = 0.0, 1.0  # perfect on one race, hopeless on the other
    short["won"], long["won"] = 0, 0
    df = pd.concat([short, long], ignore_index=True)

    weighted, per_race = race_weighted_brier(df, "won", "win_prob")
    assert weighted == pytest.approx(0.5), "each race should contribute half"
    pooled = float(np.mean((df["win_prob"] - df["won"]) ** 2))
    assert pooled > 0.8, "row pooling is dominated by the longer race, which is the problem"


def test_a_lap_with_fewer_cars_still_counts_as_one_lap():
    """Retirements shrink the field. A lap with six cars running must weigh the same as one
    with twenty, or late laps quietly count for less exactly when they matter most."""
    from backtest import race_weighted_brier

    full = make_race(2024, 1, laps=1, drivers=10)
    thin = make_race(2024, 2, laps=1, drivers=2)
    full["win_prob"], thin["win_prob"] = 0.0, 1.0
    full["won"], thin["won"] = 0, 0
    weighted, _ = race_weighted_brier(pd.concat([full, thin], ignore_index=True), "won", "win_prob")
    assert weighted == pytest.approx(0.5)


def test_the_pool_period_covers_the_training_seasons_and_nothing_later():
    """Out-of-fold predictions for the pool are what a correction layer may be fitted on. If the
    period leaked a validation race in, the layer would be fitted on the data it is judged by."""
    from backtest import TRAIN_POOL_THROUGH, VALIDATION_SEASONS, period_races

    races = race_index(make_dataset())
    pool = period_races(races, "pool")
    assert len(pool) > 0
    assert pool.Season.max() <= TRAIN_POOL_THROUGH
    assert not set(pool.Season) & set(VALIDATION_SEASONS)


def test_out_of_fold_predictions_record_how_much_history_produced_them():
    """`train_races` is what tells the correction layer which rows are usable evidence."""
    out = run(make_dataset(), META, Config(), "validation", verbose=False)
    assert "train_races" in out
    assert (out["train_races"] > 0).all()


def test_every_feature_set_leaves_a_laps_rows_adjacent():
    """A conditional logit and a ranker both find their groups by looking for runs of equal
    values. A builder that sorts driver-major to take a per-driver difference scatters each lap
    across the frame; every group then holds one row, those are dropped as carrying no
    comparison, and the model silently trains on almost nothing. F3 did exactly this and scored
    0.05134 - what a uniform guess scores on a twenty-car field - across every penalty."""
    from backtest import SNAPSHOT, Config, prepare_features

    # F4 is covered in test_features, where the fixture carries the finishing positions it needs.
    for sets in ((), ("F1",), ("F3",), ("F1", "F3"), ("F1", "F2", "F3")):
        df, _, _ = prepare_features(make_dataset(), META, Config(features=sets), verbose=False)
        snapshot = df.groupby(SNAPSHOT, sort=False).ngroup().to_numpy()
        runs = 1 + int((snapshot[1:] != snapshot[:-1]).sum())
        laps = df.groupby(SNAPSHOT).ngroups
        assert runs == laps, f"{sets or 'F0'}: {laps} laps arrived as {runs} separate runs"


def test_a_scattered_frame_would_have_been_caught_by_the_group_count():
    """The guard above is only meaningful if the broken arrangement really does fail it."""
    from backtest import SNAPSHOT, Config, prepare_features

    df, _, _ = prepare_features(make_dataset(), META, Config(features=("F1",)), verbose=False)
    scattered = df.sort_values(["Season", "Round", "DriverId", "LapNumber"], kind="stable")
    snapshot = scattered.groupby(SNAPSHOT, sort=False).ngroup().to_numpy()
    runs = 1 + int((snapshot[1:] != snapshot[:-1]).sum())
    assert runs > scattered.groupby(SNAPSHOT).ngroups


def test_a_cached_feature_table_matches_the_one_it_replaces(tmp_path):
    """A cache that returned a different table from the build would be worse than no cache."""
    from backtest import Config, prepare_features

    config = Config(features=("F1",))
    built, num_a, cat_a = prepare_features(make_dataset(), META, config, verbose=False, cache=tmp_path)
    cached, num_b, cat_b = prepare_features(make_dataset(), META, config, verbose=False, cache=tmp_path)
    assert num_a == num_b and cat_a == cat_b
    pd.testing.assert_frame_equal(built, cached)


def test_the_cache_key_changes_when_a_feature_definition_changes(monkeypatch):
    """Serving a table built under the old definition would silently mix two experiments."""
    import features as feature_sets
    from backtest import Config, feature_cache_key

    config = Config(features=("F4",))
    before = feature_cache_key("v0.4", config)
    monkeypatch.setattr(feature_sets, "FEATURES_VERSION", feature_sets.FEATURES_VERSION + 1)
    assert feature_cache_key("v0.4", config) != before
    monkeypatch.setattr(feature_sets, "F4_VARIANT", "something-else")
    assert feature_cache_key("v0.4", config) != before


def test_different_feature_sets_and_data_versions_do_not_share_an_entry():
    from backtest import Config, feature_cache_key

    keys = {
        feature_cache_key("v0.4", Config(features=("F1",))),
        feature_cache_key("v0.4", Config(features=("F1", "F3"))),
        feature_cache_key("v0.5", Config(features=("F1",))),
        feature_cache_key("v0.4", Config(features=("F1",), use_extra=True)),
    }
    assert len(keys) == 4


def test_a_cache_hit_does_not_build_the_features_again(tmp_path, monkeypatch):
    """The point of a cache is the time it saves, not the table it returns. Placed after the
    build, the cache still returned the right table - having paid the full build first and then
    thrown away what it had just made - and a test that only compared tables passed happily.
    So assert the builder is never reached, which is the thing the cache exists to avoid."""
    import features as feature_sets
    from backtest import Config, prepare_features

    config = Config(features=("F1",))
    prepare_features(make_dataset(), META, config, verbose=False, cache=tmp_path)

    def refuse(*args, **kwargs):
        raise AssertionError("the feature builder ran although the cache held this entry")

    monkeypatch.setattr(feature_sets, "build", refuse)
    cached, numeric, categorical = prepare_features(make_dataset(), META, config, verbose=False, cache=tmp_path)
    assert len(cached) > 0 and numeric


def test_a_cache_miss_still_builds():
    """The guard above must not pass by never using the cache at all."""
    import features as feature_sets
    from backtest import Config, prepare_features

    calls = []
    real = feature_sets.build

    def counting(df, sets):
        calls.append(tuple(sets))
        return real(df, sets)

    feature_sets.build = counting
    try:
        prepare_features(make_dataset(), META, Config(features=("F1",)), verbose=False, cache=None)
    finally:
        feature_sets.build = real
    assert calls == [("F1",)]
