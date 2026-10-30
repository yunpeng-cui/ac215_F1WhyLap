import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import run_experiment
from sequence_model import (
    FORECAST_FEATURES,
    SNAPSHOT,
    STATE_FEATURES,
    CausalWindowMLP,
    Standardizer,
    build_windows,
    forecast_metrics,
    grouped_softmax,
    load_history,
    snapshot_codes,
    split_prior,
)


def toy_frame():
    rows = []
    for lap in (1, 2, 3):
        for driver, won, position in (("a", 1, 1), ("b", 0, 2)):
            row = {
                "Season": 2023,
                "Round": 1,
                "LapNumber": lap,
                "DriverId": driver,
                "won": won,
                "Position": position,
            }
            row.update({feature: float(lap) for feature in STATE_FEATURES if feature != "Position"})
            rows.append(row)
    return pd.DataFrame(rows)


def random_races(races=((2022, 1), (2022, 2), (2023, 1), (2023, 2)), drivers=5, laps=6, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for season, round_ in races:
        winner = int(rng.integers(drivers))
        for lap in range(1, laps + 1):
            order = rng.permutation(drivers)
            for d in range(drivers):
                row = {"Season": season, "Round": round_, "LapNumber": lap, "DriverId": f"d{d}", "won": int(d == winner)}
                row.update({f: float(rng.normal()) for f in STATE_FEATURES})
                row["Position"] = float(order[d] + 1)
                row["RaceProgress"] = lap / laps
                rows.append(row)
    return pd.DataFrame(rows)


def prepared(seed=0):
    frame = random_races(seed=seed)
    table = build_windows(frame, history=2)
    x = Standardizer.fit(table.values).transform(table.values)
    target = Standardizer.fit(np.where(table.next_mask > 0, table.next_delta, np.nan)).transform(table.next_delta)
    target = np.where(table.next_mask > 0, target, 0.0)
    return table, x, target


def test_windows_never_cross_driver_or_race():
    table = build_windows(toy_frame(), history=2)
    first = table.frame.groupby(["Season", "Round", "DriverId"], sort=False).head(1).index
    observed = [i for i, name in enumerate(table.feature_names) if name.startswith("lag1_") and name.endswith("_observed")]
    assert np.all(table.values[first][:, observed] == 0)


def test_next_state_requires_consecutive_lap():
    frame = toy_frame()
    frame = frame[~((frame.DriverId == "a") & (frame.LapNumber == 2))]
    table = build_windows(frame, history=2)
    first_a = table.frame[(table.frame.DriverId == "a") & (table.frame.LapNumber == 1)].index[0]
    assert table.next_mask[first_a].sum() == 0


def test_duplicate_snapshot_driver_is_rejected():
    frame = toy_frame()
    with pytest.raises(ValueError, match="duplicate"):
        build_windows(pd.concat([frame, frame.iloc[[0]]]), history=2)


def test_grouped_softmax_sums_to_one():
    frame = toy_frame()
    groups = pd.factorize(pd.MultiIndex.from_frame(frame[SNAPSHOT]))[0]
    probability = grouped_softmax(np.arange(len(frame)), groups)
    sums = pd.Series(probability).groupby(groups).sum()
    assert np.allclose(sums, 1)


def test_train_and_eval_races_never_overlap_and_train_is_strictly_earlier():
    frame = random_races()
    train, evaluate = split_prior(frame, 2023, 2)
    train_races = set(map(tuple, train[["Season", "Round"]].drop_duplicates().to_numpy()))
    eval_races = set(map(tuple, evaluate[["Season", "Round"]].drop_duplicates().to_numpy()))
    assert eval_races == {(2023, 2)}
    assert not train_races & eval_races
    assert all((s, r) < (2023, 2) for s, r in train_races)


def test_scalers_are_fit_on_training_history_only():
    frame = random_races()
    train, evaluate = split_prior(frame, 2023, 2)
    reference = run_experiment.prepare(train, evaluate, history=2)
    shocked = evaluate.copy()
    shocked[STATE_FEATURES] = shocked[STATE_FEATURES] * 1000 + 50
    changed = run_experiment.prepare(train, shocked, history=2)
    np.testing.assert_array_equal(reference.x_scaler.median, changed.x_scaler.median)
    np.testing.assert_array_equal(reference.x_scaler.scale, changed.x_scaler.scale)
    np.testing.assert_array_equal(reference.target_scaler.scale, changed.target_scaler.scale)
    np.testing.assert_array_equal(reference.x_train, changed.x_train)


def test_lambda_selection_never_sees_the_evaluated_race(monkeypatch):
    frame = random_races(races=((2021, 1), (2021, 2), (2022, 1), (2022, 2), (2023, 1)))
    train, _ = split_prior(frame, 2023, 1)
    seen = []
    original = run_experiment.prepare

    def spy(tr, ev, history):
        seen.append((set(map(tuple, tr[["Season", "Round"]].drop_duplicates().to_numpy())),
                     set(map(tuple, ev[["Season", "Round"]].drop_duplicates().to_numpy()))))
        return original(tr, ev, history)

    monkeypatch.setattr(run_experiment, "prepare", spy)
    settings = run_experiment.Settings(history=2, hidden=4, winner_epochs=1, lambdas=[0.5, 2.0], inner_val_races=2)
    chosen, rows = run_experiment.select_lambda(train, settings)
    assert chosen in (0.5, 2.0) and len(rows) == 2
    inner_train, inner_val = seen[0]
    assert inner_val == {(2022, 1), (2022, 2)}
    assert all(r < min(inner_val) for r in inner_train)
    assert (2023, 1) not in inner_train | inner_val


def test_predicate_pushdown_never_materialises_sealed_seasons(tmp_path, monkeypatch):
    frame = random_races(races=((2023, 1), (2024, 1), (2025, 1), (2026, 1)))
    path = tmp_path / "inrace.parquet"
    frame.to_parquet(path, index=False)
    calls = []
    original = pd.read_parquet

    def spy(*args, **kwargs):
        calls.append(kwargs.get("filters"))
        return original(*args, **kwargs)

    monkeypatch.setattr(pd, "read_parquet", spy)
    loaded = load_history(path, max_season=2024)
    assert calls == [[("Season", "<=", 2024)]]
    assert loaded.Season.max() == 2024
    with pytest.raises(ValueError, match="sealed"):
        load_history(path, max_season=2025)


def test_sealed_seasons_cannot_reach_a_fit_or_transform():
    frame = random_races(races=((2024, 1), (2025, 1)))
    with pytest.raises(ValueError, match="sealed"):
        build_windows(frame, history=2)


def test_model_winner_probabilities_sum_to_one_per_snapshot():
    table, x, _ = prepared()
    model = CausalWindowMLP(x.shape[1], hidden=6, seed=1)
    probability = model.predict_winner(x, table.frame)
    sums = pd.Series(probability).groupby(snapshot_codes(table.frame)).sum()
    assert np.allclose(sums, 1)


@pytest.mark.parametrize("optimizer", ["sgd", "adam"])
def test_joint_training_updates_encoder_and_both_heads(optimizer):
    table, x, target = prepared()
    model = CausalWindowMLP(x.shape[1], hidden=6, seed=1)
    before = model.parameters()
    model.fit_joint(x, table.frame, target, table.next_mask, lam=1.0, epochs=1, lr=0.01, optimizer=optimizer)
    after = model.parameters()
    # `bw` is excluded: a per-snapshot softmax is shift invariant, so its gradient is exactly zero.
    for name in ("w1", "b1", "ww", "wp", "bp"):
        assert not np.allclose(before[name], after[name]), name

    winner_only = CausalWindowMLP(x.shape[1], hidden=6, seed=1)
    winner_only.fit_joint(x, table.frame, target, table.next_mask, lam=0.0, epochs=1, lr=0.01, optimizer=optimizer)
    # The forecast loss must change the shared encoder, not only its own head.
    assert not np.allclose(winner_only.w1, after["w1"])


@pytest.mark.parametrize("optimizer", ["sgd", "adam"])
def test_lambda_zero_is_exactly_winner_only(optimizer):
    table, x, target = prepared()
    garbage = np.random.default_rng(5).normal(size=target.shape) * 100
    a = CausalWindowMLP(x.shape[1], hidden=6, seed=3)
    b = CausalWindowMLP(x.shape[1], hidden=6, seed=3)
    c = CausalWindowMLP(x.shape[1], hidden=6, seed=3)
    initial = a.parameters()
    a.fit_joint(x, table.frame, target, table.next_mask, lam=0.0, epochs=2, optimizer=optimizer)
    b.fit_joint(x, table.frame, garbage, table.next_mask, lam=0.0, epochs=2, optimizer=optimizer)
    c.fit_winner(x, table.frame, epochs=2, optimizer=optimizer)
    for name, value in a.parameters().items():
        np.testing.assert_array_equal(value, b.parameters()[name])
        np.testing.assert_array_equal(value, c.parameters()[name])
    np.testing.assert_array_equal(a.wp, initial["wp"])
    np.testing.assert_array_equal(a.bp, initial["bp"])


def test_frozen_encoder_keeps_forecast_output_unchanged():
    table, x, target = prepared()
    model = CausalWindowMLP(x.shape[1], hidden=6, seed=2)
    model.pretrain(x, target, table.next_mask, epochs=1)
    forecast = model.predict_delta(x)
    frozen = model.copy()
    frozen.fit_winner(x, table.frame, epochs=2, encoder_lr_scale=0.0)
    np.testing.assert_array_equal(frozen.w1, model.w1)
    np.testing.assert_array_equal(frozen.predict_delta(x), forecast)


def test_predictions_are_invariant_to_driver_row_order():
    frame = random_races(seed=4)
    table = build_windows(frame, history=2)
    scaler = Standardizer.fit(table.values)
    model = CausalWindowMLP(table.values.shape[1], hidden=6, seed=1)
    reference = table.frame[SNAPSHOT + ["DriverId"]].assign(p=model.predict_winner(scaler.transform(table.values), table.frame))

    rng = np.random.default_rng(9)
    shuffled = frame.sample(frac=1.0, random_state=11).copy()
    # Rename drivers so that sorted driver order inside each snapshot is also permuted.
    mapping = {f"d{i}": f"d{j}" for i, j in enumerate(rng.permutation(5))}
    shuffled["DriverId"] = shuffled["DriverId"].map(mapping)
    permuted = build_windows(shuffled, history=2)
    probability = model.predict_winner(scaler.transform(permuted.values), permuted.frame)
    inverse = {v: k for k, v in mapping.items()}
    other = permuted.frame[SNAPSHOT + ["DriverId"]].assign(p=probability, DriverId=lambda d: d.DriverId.map(inverse))
    joined = reference.merge(other, on=SNAPSHOT + ["DriverId"], suffixes=("", "_perm"))
    assert len(joined) == len(reference)
    np.testing.assert_allclose(joined.p, joined.p_perm, rtol=0, atol=1e-12)


def test_fixed_seed_reproduces_training_exactly():
    table, x, target = prepared()
    runs = []
    for _ in range(2):
        model = CausalWindowMLP(x.shape[1], hidden=6, seed=7)
        model.pretrain(x, target, table.next_mask, epochs=1, seed=7, optimizer="adam")
        model.fit_joint(x, table.frame, target, table.next_mask, lam=1.0, epochs=2, seed=7, optimizer="adam")
        runs.append((model.predict_winner(x, table.frame), model.predict_delta(x)))
    np.testing.assert_array_equal(runs[0][0], runs[1][0])
    np.testing.assert_array_equal(runs[0][1], runs[1][1])


def test_forecast_baselines_are_scored_per_target():
    table = build_windows(random_races(), history=2)
    metrics = forecast_metrics(table, np.zeros_like(table.next_delta))
    assert set(metrics) == {"Position", "GapToLeader", "PaceRel3", "TyreLife", "StopIncrement", "PitEntry"}
    for name in ("Position", "GapToLeader", "PaceRel3", "TyreLife"):
        # A zero-delta model is the persistence baseline.
        assert metrics[name]["model_mae"] == pytest.approx(metrics[name]["persistence_mae"])
    assert FORECAST_FEATURES[-1] == "PitThisLap"


def test_pit_entry_excludes_cars_already_in_the_pit_lane():
    frame = random_races()
    frame["PitThisLap"] = 0.0
    frame.loc[(frame.DriverId == "d0") & (frame.LapNumber.isin([2, 3])), "PitThisLap"] = 1.0
    table = build_windows(frame, history=2)
    metrics = forecast_metrics(table, None)
    # d0 enters at lap 2 (an event seen from lap 1); lap 2 -> 3 continues an existing pit and is excluded.
    races = frame[["Season", "Round"]].drop_duplicates().shape[0]
    assert metrics["PitEntry"]["event_rate"] * metrics["PitEntry"]["rows"] == pytest.approx(races)


def test_fold_cache_round_trips_exactly(tmp_path):
    frame = random_races(races=((2021, 1), (2021, 2), (2022, 1), (2022, 2), (2023, 1)))
    settings = run_experiment.Settings(history=2, hidden=4, winner_epochs=1, pretrain_epochs=1, lambdas=[1.0],
                                       inner_val_races=2, tree={"n_estimators": 5, "min_child_samples": 2})
    fresh = run_experiment.cached_fold(frame, 2023, 1, settings, tmp_path)
    again = run_experiment.cached_fold(frame, 2023, 1, settings, tmp_path)
    assert fresh[2]["cached"] is False and again[2]["cached"] is True
    pd.testing.assert_frame_equal(fresh[0].reset_index(drop=True), again[0])
    for name, value in fresh[1].predictions.items():
        np.testing.assert_array_equal(value, again[1].predictions[name])
    assert fresh[2]["max_train_season"] == 2022
