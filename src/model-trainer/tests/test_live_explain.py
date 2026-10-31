"""Tests for the seam between the three models and the live plumbing.

What matters here is not accuracy - the backtest measures that - but that the three really run
side by side and come back in a shape the runner and the frontend can use without special cases.
The failure this guards against is the one that would not be visible on screen: two of the three
quietly serving the same numbers, or an explanation that belongs to a different model than the
label above it.
"""

import json

import numpy as np
import pandas as pd
import pytest
from live_explain import (
    MODEL_IDS,
    check_contiguous,
    explain_all,
    fit_all,
    leader,
    load_bundles,
    normalise,
    predict_all,
    save_bundles,
)

NUMERIC = ["Position", "GapToLeader", "TyreLife", "laps_since_pit"]
CATEGORICAL = ["Compound"]


def season(laps: int = 50, drivers: int = 8, seed: int = 0):
    rng = np.random.default_rng(seed)
    rows = []
    for lap in range(laps):
        order = np.argsort(-rng.normal(size=drivers))
        for rank, who in enumerate(order):
            rows.append(
                {
                    "DriverId": f"DRV{who:02d}",
                    "LapNumber": lap,
                    "Position": float(rank + 1),
                    "GapToLeader": float(rank) * 1.8,
                    "TyreLife": float((lap + who) % 25 + 1),
                    "laps_since_pit": float((lap * 2 + who) % 20),
                    "Compound": ["SOFT", "MEDIUM", "HARD"][(lap + who) % 3],
                    "won": 1 if rank == 0 else 0,
                    "podium": 1 if rank < 3 else 0,
                }
            )
    return pd.DataFrame(rows)


@pytest.fixture(scope="module")
def trained():
    frame = season()
    bundles = fit_all(frame, NUMERIC, CATEGORICAL, groups=frame["LapNumber"].to_numpy())
    return bundles, frame


def snapshot(frame: pd.DataFrame, lap: int) -> pd.DataFrame:
    return frame[frame["LapNumber"] == lap].reset_index(drop=True)


# ---------- all three, really ----------


def test_every_model_is_fitted_and_none_is_a_copy_of_another(trained):
    bundles, frame = trained
    assert set(bundles) == set(MODEL_IDS)
    rows = snapshot(frame, 10)
    out = predict_all(rows, bundles, np.zeros(len(rows)))
    for a, b in ((0, 1), (0, 2), (1, 2)):
        assert not np.allclose(out[MODEL_IDS[a]], out[MODEL_IDS[b]]), f"{MODEL_IDS[a]} and {MODEL_IDS[b]} agree exactly"


@pytest.mark.parametrize("target", ["won", "podium"])
def test_each_models_probabilities_add_up_over_the_snapshot(trained, target):
    bundles, frame = trained
    rows = snapshot(frame, 12)
    out = predict_all(rows, bundles, np.zeros(len(rows)), target=target)
    for model_id, values in out.items():
        assert values.sum() == pytest.approx(1 if target == "won" else 3, abs=1e-6), model_id
        assert np.all(values >= 0) and np.all(values <= 1)


def test_two_snapshots_are_normalised_apart_not_together(trained):
    bundles, frame = trained
    rows = pd.concat([snapshot(frame, 3), snapshot(frame, 4)], ignore_index=True)
    groups = np.repeat([0, 1], len(rows) // 2)
    out = predict_all(rows, bundles, groups)
    for model_id, values in out.items():
        totals = pd.Series(values).groupby(groups).sum()
        assert np.allclose(totals.to_numpy(), 1.0), model_id


def test_a_column_the_live_feed_has_not_produced_yet_does_not_crash_a_tick(trained):
    """Early in a session some derived columns are still empty. A tick that raises is a tick
    that publishes nothing, and the page goes stale with no indication why."""
    bundles, frame = trained
    rows = snapshot(frame, 5).drop(columns=["laps_since_pit"])
    out = predict_all(rows, bundles, np.zeros(len(rows)))
    for model_id, values in out.items():
        assert np.isfinite(values).all(), model_id


# ---------- the explanations ----------


def test_each_model_explains_itself_and_the_three_differ(trained):
    bundles, frame = trained
    out = explain_all(snapshot(frame, 21), snapshot(frame, 20), bundles, "DRV00", (2026, 1, 21), "2026-10-30T18:31:00Z")
    assert set(out) == set(MODEL_IDS)
    for model_id, block in out.items():
        assert block["pack"]["model_version"] == model_id, "an explanation labelled with the wrong model"
        assert block["lines"], model_id
    texts = [" ".join(block["lines"]) for block in out.values()]
    assert len(set(texts)) > 1, "three models produced identical prose"


def test_an_explanation_is_json_serialisable_as_it_stands(trained):
    """It goes into snapshot.json. A numpy float in there fails at publish time, during a
    session, which is the worst place to find it."""
    bundles, frame = trained
    out = explain_all(snapshot(frame, 9), snapshot(frame, 8), bundles, "DRV01", (2026, 1, 9), "2026-10-30T18:31:00Z")
    json.dumps(out, ensure_ascii=False)


def test_the_first_snapshot_of_a_session_describes_the_standing_picture_only(trained):
    """There is no move to explain yet, and measuring one against an invented starting point
    would put a made-up number on screen in the first thirty seconds of the session."""
    bundles, frame = trained
    out = explain_all(snapshot(frame, 0), None, bundles, "DRV00", (2026, 1, 0), "2026-10-30T18:31:00Z")
    for model_id, block in out.items():
        assert "blocks" not in block["pack"], model_id
        assert block["pack"]["level"]["threats"], model_id


def test_a_driver_who_is_not_running_is_skipped_rather_than_invented(trained):
    bundles, frame = trained
    out = explain_all(
        snapshot(frame, 7), snapshot(frame, 6), bundles, "NOT_RUNNING", (2026, 1, 7), "2026-10-30T18:31:00Z"
    )
    assert out == {}


# ---------- who the panel follows ----------


def test_the_panel_follows_the_models_average_rather_than_one_of_them(trained):
    """If the explained driver changed whenever the selected model changed, the panel would look
    like it was disagreeing with itself. The models disagree about the level much more than
    about the order, so the mean is stable."""
    bundles, frame = trained
    rows = snapshot(frame, 15)
    probabilities = predict_all(rows, bundles, np.zeros(len(rows)))
    drivers = rows["DriverId"].tolist()
    who = leader(probabilities, drivers)
    assert who in drivers
    mean = np.mean([probabilities[m] for m in MODEL_IDS], axis=0)
    assert who == drivers[int(np.argmax(mean))]


# ---------- the artifact ----------


def test_a_saved_bundle_comes_back_predicting_the_same_numbers(trained, tmp_path):
    bundles, frame = trained
    save_bundles(bundles, tmp_path)
    rows = snapshot(frame, 2)
    before = predict_all(rows, bundles, np.zeros(len(rows)))
    after = predict_all(rows, load_bundles(tmp_path), np.zeros(len(rows)))
    for model_id in MODEL_IDS:
        assert np.allclose(before[model_id], after[model_id])


def test_a_bundle_missing_a_model_is_refused_at_load_rather_than_at_serve(trained, tmp_path):
    """Finding out mid-session that one of the three was never fitted is finding out too late."""
    bundles, _frame = trained
    save_bundles({k: v for k, v in bundles.items() if k != "ebm"}, tmp_path)
    with pytest.raises(ValueError, match="ebm"):
        load_bundles(tmp_path)


@pytest.mark.parametrize(
    ("problem", "expected"),
    [("missing file", FileNotFoundError), ("missing model", ValueError)],
)
def test_loading_raises_something_an_ordinary_except_can_catch(trained, tmp_path, problem, expected):
    """`SystemExit` descends from `BaseException`, so a caller's `except Exception` fallback
    never runs and the process exits instead. The runner has a fallback path for exactly this
    and the first version of this module walked straight past it."""
    bundles, _frame = trained
    if problem == "missing model":
        save_bundles({k: v for k, v in bundles.items() if k != "lightgbm"}, tmp_path)
    with pytest.raises(expected):
        load_bundles(tmp_path)
    try:
        load_bundles(tmp_path)
    except Exception:
        pass  # the point of the test: a plain `except Exception` is enough


# ---------- the total has to survive the cap ----------


def test_normalise_leaves_an_all_zero_snapshot_alone_rather_than_dividing_by_it(trained):
    values = np.zeros(4)
    assert np.allclose(normalise(values, np.zeros(4), 1), values)


def test_a_near_certain_car_does_not_cost_the_snapshot_its_total():
    """Scaling then clipping at 1.0 throws away whatever was clipped - the podium figures came
    out summing to 2.90-2.97 instead of 3.00 in the first live rehearsal. Three numbers side by
    side that do not add to three is the kind of thing a viewer checks."""
    values = np.array([0.95, 0.60, 0.50, 0.05, 0.02])
    out = normalise(values, np.zeros(5), 3)
    assert out.sum() == pytest.approx(3.0)
    assert out.max() <= 1.0


@pytest.mark.parametrize("total", [1, 3])
def test_nobody_exceeds_certainty_however_lopsided_the_field(total):
    values = np.array([0.99, 0.98, 0.97, 0.40, 0.01])
    out = normalise(values, np.zeros(5), total)
    assert out.max() <= 1.0 + 1e-12
    assert out.sum() == pytest.approx(total)


def test_a_field_smaller_than_the_podium_tops_out_instead_of_looping():
    """Two cars cannot carry three podium places. The honest answer is both at 100%, and the
    water-filling has to stop rather than search for somewhere to put the last place."""
    out = normalise(np.array([0.8, 0.6]), np.zeros(2), 3)
    assert np.allclose(out, 1.0)


def test_each_snapshot_is_normalised_against_itself():
    values = np.array([0.9, 0.1, 0.5, 0.5])
    out = normalise(values, np.array([0, 0, 1, 1]), 1)
    assert out[:2].sum() == pytest.approx(1.0)
    assert out[2:].sum() == pytest.approx(1.0)


# ---------- the failure that does not announce itself ----------


def test_a_table_sorted_by_driver_is_refused_rather_than_fitted(trained):
    """The conditional logit scans for runs of equal group values. Sorted by driver instead of
    by lap, nearly every group becomes a single row and the fit succeeds on a table where almost
    nothing is a contest - no error, no warning, just scores that mean nothing. The caller is
    not trusted to have sorted; the check is here."""
    frame = season(laps=6, drivers=4)
    scattered = frame.sort_values(["DriverId", "LapNumber"]).reset_index(drop=True)
    with pytest.raises(ValueError, match="contiguous"):
        fit_all(scattered, NUMERIC, CATEGORICAL, groups=scattered["LapNumber"].to_numpy())


def test_predicting_on_a_scattered_snapshot_is_refused_too(trained):
    bundles, frame = trained
    rows = pd.concat([snapshot(frame, 3), snapshot(frame, 4)], ignore_index=True)
    interleaved = np.tile([0, 1], len(rows) // 2)
    with pytest.raises(ValueError, match="contiguous"):
        predict_all(rows, bundles, interleaved)


def test_a_properly_sorted_table_passes_the_check(trained):
    """Guards the guard: a check that refused everything would pass the test above for the
    wrong reason."""
    frame = season(laps=6, drivers=4)
    assert check_contiguous(frame["LapNumber"].to_numpy()) is not None
