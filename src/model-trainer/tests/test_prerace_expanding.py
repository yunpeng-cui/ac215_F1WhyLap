"""The expanding-window pre-race trainer on a small synthetic championship (no data download).

Run: cd src/model-trainer && uv run pytest tests/test_prerace_expanding.py
"""

from itertools import permutations

import numpy as np
import pandas as pd
import pytest
import train_prerace_expanding as t

TEAMS = ["red", "blue", "green", "gold"]


def championship(seasons=(2017, 2018), rounds=6, drivers=8, seed=0) -> pd.DataFrame:
    """Drivers with a fixed hidden pace; grid and finish follow it with noise."""
    rng = np.random.default_rng(seed)
    pace = np.linspace(0, 3, drivers)
    rows = []
    for season in seasons:
        for rnd in range(1, rounds + 1):
            quali = pace + rng.normal(0, 0.6, drivers)
            grid = quali.argsort().argsort() + 1
            finish = (pace + rng.normal(0, 0.9, drivers)).argsort().argsort() + 1
            for i in range(drivers):
                rows.append({
                    "Season": season, "Round": rnd, "DriverId": f"d{i}", "Driver": f"D{i}", "TeamId": TEAMS[i // 2],
                    "Team": TEAMS[i // 2], "GridPosition": float(grid[i]), "QualiPosition": float(grid[i]),
                    "QualiGapPct": float(quali[i] - quali.min()), "PitLaneStart": 0, "QualiPositionMissing": 0,
                    "Q1Missing": 0, "FinishPosition": float(finish[i]),
                    "Status": "Finished" if finish[i] < drivers else "Retired",
                })  # fmt: skip
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def features():
    return t.build_features(championship())


def test_history_never_sees_the_current_or_a_later_race(features):
    """Changing every result from a race on must not move any feature of that race or earlier."""
    raw = championship()
    cut = (raw["Season"] == 2018) & (raw["Round"] >= 3)
    changed = raw.copy()
    changed.loc[cut, "FinishPosition"] = changed.loc[cut, "FinishPosition"].to_numpy()[::-1]
    changed.loc[cut, "Status"] = "Retired"
    other = t.build_features(changed)
    keep = ~((features["Season"] == 2018) & (features["Round"] > 3))
    columns = [c for c in t.RICH if c not in ("TeammateQualiGap",)]
    pd.testing.assert_frame_equal(features.loc[keep, columns], other.loc[keep, columns])


def test_cross_season_history_carries_over(features):
    first_2018 = features[(features["Season"] == 2018) & (features["Round"] == 1)]
    assert first_2018["DriverFormLong"].notna().all()  # carried from 2017
    assert (first_2018["PriorRaceCount"] == 0).all()  # the season-reset history starts again


def test_periods(features):
    assert set(features.loc[features["Season"] == 2017, "Split"]) == {"warmup"}
    assert set(features.loc[features["Season"] == 2018, "Split"]) == {"validation"}


def test_podium_from_strengths_is_exact_plackett_luce():
    w = np.array([5.0, 3.0, 1.0, 0.5, 0.2])
    exact = np.zeros(len(w))
    for order in permutations(range(len(w))):
        p, rest = 1.0, w.sum()
        for k in order:
            p *= w[k] / rest
            rest -= w[k]
        for k in order[:3]:
            exact[k] += p
    np.testing.assert_allclose(t.podium_from_strengths(w), exact, atol=1e-12)
    assert t.podium_from_strengths(w).sum() == pytest.approx(3.0)


def test_normalise_podium_sums_to_three_and_caps_at_one():
    p = t.normalise_podium(np.array([0.99, 0.95, 0.9, 0.4, 0.1, 0.05]))
    assert p.sum() == pytest.approx(3.0)
    assert (p <= 1.0 + 1e-12).all() and (p > 0).all()


@pytest.mark.parametrize("name", ["original", "condlogit", "lightgbm"])
def test_shap_adds_up_to_the_win_probability(features, name):
    train = features[features["Season"] == 2017]
    race = features[(features["Season"] == 2018) & (features["Round"] == 1)]
    settings = {"lightgbm": {"n_estimators": 30, "min_child_samples": 5}}.get(name, {})
    model = t.make(name, settings).fit(train)
    win = model.predict_race(race, np.random.default_rng(0))[0]
    phi, reference, probability = t.race_shap(model, race)
    np.testing.assert_allclose(probability, win, atol=1e-9)
    np.testing.assert_allclose(reference + phi.sum(axis=1), probability, atol=1e-9)


def test_condlogit_learns_that_the_front_of_the_grid_wins(features):
    train = features[features["Season"] == 2017]
    model = t.make("condlogit", {"l2": 0.1}).fit(train)
    race = features[(features["Season"] == 2018) & (features["Round"] == 1)]
    win, podium, position = model.predict_race(race, np.random.default_rng(0))
    assert win.sum() == pytest.approx(1.0) and podium.sum() == pytest.approx(3.0)
    pole = race["GridPosition"].to_numpy() == 1
    last = race["GridPosition"].to_numpy() == race["GridPosition"].max()
    assert win[pole][0] > win[last][0]


def test_run_refits_before_every_race_on_earlier_races_only(features):
    _, scored, _ = t.run(features, {"lightgbm": {"n_estimators": 20, "min_child_samples": 5}}, shap=False,
                         log=lambda *_: None)  # fmt: skip
    rounds = scored[scored["model"] == "grid"].sort_values(["Season", "Round"])
    # 2017 is training only; the n-th 2018 race was fitted on 6 + (n - 1) earlier races
    assert (rounds["Season"] == 2018).all()
    assert rounds["trainRaces"].tolist() == [6 + i for i in range(6)]
    for name in ("condlogit", "lightgbm", "ensemble"):
        rows = scored[scored["model"] == name]
        np.testing.assert_allclose(rows["win_sum"], 1.0, atol=1e-9)


def test_race_scores():
    race = pd.DataFrame({"FinishPosition": [1, 2, 3, 4]})
    s = t.race_scores(race, [0.7, 0.2, 0.05, 0.05], [0.9, 0.8, 0.7, 0.6], [1, 2, 3, 4])
    assert s["top_pick_won"] and s["winner_rank"] == 1 and s["podium_hits"] == 3
    assert s["win_brier"] == pytest.approx(((0.3) ** 2 + 0.2**2 + 0.05**2 * 2) / 4)
    assert s["winner_log_loss"] == pytest.approx(-np.log(0.7))
    assert s["position_mae"] == 0


def test_era_reset_forgets_team_history_at_a_regulation_change():
    raw = championship(seasons=(2021, 2022))
    kept = t.build_features(raw, "none")
    team = t.build_features(raw, "team")
    everything = t.build_features(raw, "all")
    first = (kept["Season"] == 2022) & (kept["Round"] == 1)
    assert kept.loc[first, "TeamFormLong"].notna().all()
    assert team.loc[first, "TeamFormLong"].isna().all() and team.loc[first, "TeamQualiGap3"].isna().all()
    assert team.loc[first, "DriverFormLong"].notna().all()  # "team" keeps the drivers' record
    assert everything.loc[first, "DriverFormLong"].isna().all()
    # before the change nothing differs
    before = kept["Season"] == 2021
    pd.testing.assert_frame_equal(kept.loc[before, t.RICH], everything.loc[before, t.RICH])
    with pytest.raises(ValueError):
        t.build_features(raw, "some")


def test_recency_weights_halve_every_half_life(features):
    train = features[features["Season"] == 2017]
    w = t.recency_weights(train, 2)
    newest, two_back = train["RaceIndex"].max(), train["RaceIndex"].max() - 2
    assert w[(train["RaceIndex"] == newest).to_numpy()][0] == pytest.approx(1.0)
    assert w[(train["RaceIndex"] == two_back).to_numpy()][0] == pytest.approx(0.5)
    assert (t.recency_weights(train, None) == 1).all()


def test_temperature_sharpens_a_timid_forecast():
    # the favourite always wins but is given only 40%: the fitted exponent should sharpen (a > 1)
    history = [(np.array([0.4, 0.3, 0.2, 0.1]), np.array([1, 0, 0, 0]))] * 30
    a = t.fit_temperature(history)
    assert a > 1.5
    assert t.fit_temperature(history[:5]) == 1.0  # too few earlier races: unchanged
    win, podium = t.temper("condlogit", np.array([0.4, 0.3, 0.2, 0.1]), None, a)
    assert win.sum() == pytest.approx(1.0) and podium.sum() == pytest.approx(3.0) and win[0] > 0.4


@pytest.mark.parametrize("name", ["condlogit", "lightgbm"])
def test_shap_adds_up_to_the_calibrated_probability(features, name):
    train = features[features["Season"] == 2017]
    race = features[(features["Season"] == 2018) & (features["Round"] == 1)]
    settings = {"lightgbm": {"n_estimators": 30, "min_child_samples": 5}}.get(name, {})
    model = t.make(name, settings).fit(train)
    win, podium, _ = model.predict_race(race, np.random.default_rng(0))
    served, _ = t.temper(name, win, podium, 1.4)
    phi, reference, probability = t.race_shap(model, race, 1.4)
    np.testing.assert_allclose(probability, served, atol=1e-9)
    np.testing.assert_allclose(reference + phi.sum(axis=1), served, atol=1e-9)


def test_calibrated_run_fits_each_temperature_on_earlier_races_only(features):
    settings = {"calibrate": True, "lightgbm": {"n_estimators": 20, "min_child_samples": 5}}
    _, scored, _ = t.run(features, settings, models=("condlogit", "lightgbm"), shap=False, log=lambda *_: None)
    # 6 predicted races < CALIBRATION_MIN_RACES: nothing has enough history to be tempered yet
    assert (scored["temperature"] == 1.0).all()
    for name in ("condlogit", "lightgbm", "ensemble"):
        np.testing.assert_allclose(scored.loc[scored["model"] == name, "win_sum"], 1.0, atol=1e-9)


def test_neural_logit_gradient_matches_finite_differences(features, monkeypatch):
    from scipy.optimize import check_grad

    captured = {}
    real = t.minimize

    def spy(fun, x0, **kwargs):
        captured["fun"], captured["x0"] = fun, x0
        return real(fun, x0, **kwargs)

    monkeypatch.setattr(t, "minimize", spy)
    t.NNLogit(t.RICH, hidden=3, l2=0.1, seeds=1, maxiter=5).fit(features[features["Season"] == 2017])
    fun, x0 = captured["fun"], captured["x0"] + 0.05
    error = check_grad(lambda th: fun(th)[0], lambda th: fun(th)[1], x0)
    assert error < 1e-4 * max(1.0, np.linalg.norm(fun(x0)[1]))


def test_neural_logit_is_a_race_distribution_with_exact_shap(features):
    train = features[features["Season"] == 2017]
    race = features[(features["Season"] == 2018) & (features["Round"] == 1)]
    model = t.make("nnlogit", {"hidden": 4, "l2": 0.01, "seeds": 2, "maxiter": 50}).fit(train)
    win, podium, position = model.predict_race(race, np.random.default_rng(0))
    assert win.sum() == pytest.approx(1.0) and podium.sum() == pytest.approx(3.0)
    served, _ = t.temper("nnlogit", win, podium, 1.3)
    phi, reference, probability = t.race_shap(model, race, 1.3)
    np.testing.assert_allclose(reference + phi.sum(axis=1), served, atol=1e-9)
