"""Tests for the derived features.

The pattern that matters: compute a feature, then change a value that lies in the *future* of a
row, recompute, and assert that row did not move. A leaking feature scores beautifully in
backtest and is unavailable in production, and nothing about the number looks wrong.
"""

import numpy as np
import pandas as pd
import pytest
from features import (
    build,
    circuit_context,
    clean_gaps,
    field_strategy,
    gap_dynamics,
    identity_and_history,
    lapped_state,
    neutral_state,
    pit_cost,
    teammate_reference,
)


def frame(rows: list[dict]) -> pd.DataFrame:
    base = {
        "Season": 2024,
        "Round": 1,
        "DriverId": "d1",
        "TeamId": "t1",
        "EventName": "Test GP",
        "Position": 1,
        "GapToLeader": 0.0,
        "GapToAhead": np.nan,
        "GapToBehind": 1.0,
        "TyreLife": 5.0,
        "OwesStop": 0,
        "PitThisLap": 0,
        "LapTimeRel": 1.0,
        "PaceRel3": 1.0,
        "is_sc": 0,
        "is_vsc": 0,
        "is_red": 0,
    }
    return pd.DataFrame([{**base, **r} for r in rows])


def one_driver(n: int, **overrides) -> pd.DataFrame:
    rows = [{"LapNumber": i + 1, **{k: v[i] for k, v in overrides.items()}} for i in range(n)]
    return frame(rows)


# ---------- negative gaps ----------


def test_negative_gaps_are_clipped_to_zero():
    df = frame([{"LapNumber": 1, "GapToAhead": -59.0, "GapToBehind": -0.06}])
    out = clean_gaps(df)
    assert out.loc[0, "GapToAhead"] == 0.0
    assert out.loc[0, "GapToBehind"] == 0.0


def test_clipping_leaves_valid_gaps_untouched():
    df = frame([{"LapNumber": 1, "GapToAhead": 2.5, "GapToBehind": 1.1}])
    out = clean_gaps(df)
    assert out.loc[0, "GapToAhead"] == 2.5 and out.loc[0, "GapToBehind"] == 1.1


# ---------- safety car state ----------


def test_safety_car_state_counts_laps_since_it_came_out():
    df = one_driver(6, is_sc=[0, 0, 1, 1, 1, 0])
    out = neutral_state(df).sort_values("LapNumber")
    assert list(out["laps_since_neutral_start"]) == [0, 0, 1, 2, 3, 0]
    assert list(out["neutral_just_ended"]) == [0, 0, 0, 0, 0, 1]


def test_gap_before_the_safety_car_is_the_gap_on_the_lap_before_it_came_out():
    """The feature that exists because a safety car destroys GapToLeader for everyone."""
    df = one_driver(5, is_sc=[0, 0, 1, 1, 0], GapToLeader=[20.0, 18.0, 2.0, 1.5, 19.0])
    out = neutral_state(df).sort_values("LapNumber").reset_index(drop=True)
    assert out.loc[2, "gap_to_leader_before_neutral"] == 18.0  # lap 2's gap, not lap 3's
    assert out.loc[3, "gap_to_leader_before_neutral"] == 18.0  # carried through the period
    assert pd.isna(out.loc[4, "gap_to_leader_before_neutral"])  # green again
    assert out.loc[2, "gap_compression"] == pytest.approx(16.0)


def test_a_second_safety_car_period_anchors_to_its_own_start():
    df = one_driver(7, is_sc=[0, 1, 1, 0, 0, 1, 1], GapToLeader=[30.0, 3.0, 3.0, 25.0, 28.0, 4.0, 4.0])
    out = neutral_state(df).sort_values("LapNumber").reset_index(drop=True)
    assert out.loc[1, "gap_to_leader_before_neutral"] == 30.0
    assert out.loc[5, "gap_to_leader_before_neutral"] == 28.0  # the newer period, not the older


def test_safety_car_state_does_not_use_future_laps():
    laps = [0, 0, 0, 0]
    before = neutral_state(one_driver(4, is_sc=list(laps))).sort_values("LapNumber")
    after = neutral_state(one_driver(4, is_sc=[0, 0, 0, 1])).sort_values("LapNumber")
    cols = ["laps_since_neutral_start", "neutral_laps_so_far", "gap_to_leader_before_neutral"]
    pd.testing.assert_frame_equal(
        before.head(3)[cols].reset_index(drop=True), after.head(3)[cols].reset_index(drop=True)
    )


def test_vsc_and_red_flag_also_count_as_neutral():
    assert neutral_state(one_driver(2, is_vsc=[1, 0]))["is_neutral"].tolist() == [1, 0]
    assert neutral_state(one_driver(2, is_red=[1, 0]))["is_neutral"].tolist() == [1, 0]


# ---------- pit cost ----------


def test_the_cost_of_a_stop_is_not_known_on_the_lap_it_happens():
    df = one_driver(4, PitThisLap=[0, 1, 0, 0], PitLaneTime=[np.nan, 22.4, np.nan, np.nan])
    out = pit_cost(df).sort_values("LapNumber").reset_index(drop=True)
    assert pd.isna(out.loc[1, "last_pit_cost"]), "the in-lap must not see its own stop time"
    assert out.loc[2, "last_pit_cost"] == pytest.approx(22.4)
    assert out.loc[3, "last_pit_cost"] == pytest.approx(22.4)


def test_laps_since_pit_resets_at_each_stop():
    df = one_driver(6, PitThisLap=[0, 1, 0, 0, 1, 0])
    out = pit_cost(df).sort_values("LapNumber").reset_index(drop=True)
    assert list(out["laps_since_pit"]) == [0, 0, 1, 2, 0, 1]


def test_pit_cost_does_not_use_a_future_stop():
    before = pit_cost(one_driver(4, PitThisLap=[0, 0, 0, 0], PitLaneTime=[np.nan] * 4))
    after = pit_cost(one_driver(4, PitThisLap=[0, 0, 0, 1], PitLaneTime=[np.nan, np.nan, np.nan, 25.0]))
    cols = ["last_pit_cost", "laps_since_pit"]
    pd.testing.assert_frame_equal(
        before.head(3)[cols].reset_index(drop=True), after.head(3)[cols].reset_index(drop=True)
    )


# ---------- field strategy ----------


def test_cars_ahead_owing_a_stop_counts_only_the_cars_in_front():
    df = frame(
        [
            {"DriverId": "a", "Position": 1, "OwesStop": 1, "TyreLife": 10.0, "GapToLeader": 0.0},
            {"DriverId": "b", "Position": 2, "OwesStop": 0, "TyreLife": 4.0, "GapToLeader": 3.0},
            {"DriverId": "c", "Position": 3, "OwesStop": 1, "TyreLife": 20.0, "GapToLeader": 9.0},
        ]
    )
    df["LapNumber"] = 10
    out = field_strategy(df).set_index("DriverId")
    assert out.loc["a", "cars_ahead_owing_stop"] == 0
    assert out.loc["b", "cars_ahead_owing_stop"] == 1  # only the leader
    assert out.loc["c", "cars_ahead_owing_stop"] == 1
    assert out.loc["a", "cars_behind_owing_stop"] == 1  # c, not itself


def test_tyre_age_delta_compares_with_the_car_directly_ahead():
    df = frame(
        [
            {"DriverId": "a", "Position": 1, "TyreLife": 20.0},
            {"DriverId": "b", "Position": 2, "TyreLife": 5.0},
        ]
    )
    df["LapNumber"] = 10
    out = field_strategy(df).set_index("DriverId")
    assert pd.isna(out.loc["a", "tyre_age_delta_vs_ahead"])  # the leader has nobody ahead
    assert out.loc["b", "tyre_age_delta_vs_ahead"] == pytest.approx(-15.0)  # 15 laps fresher


def test_cars_within_two_seconds_excludes_the_driver_themselves():
    df = frame(
        [
            {"DriverId": "a", "Position": 1, "GapToLeader": 0.0},
            {"DriverId": "b", "Position": 2, "GapToLeader": 1.0},
            {"DriverId": "c", "Position": 3, "GapToLeader": 30.0},
        ]
    )
    df["LapNumber"] = 5
    out = field_strategy(df).set_index("DriverId")
    assert out.loc["a", "cars_within_2s"] == 1
    assert out.loc["c", "cars_within_2s"] == 0


# ---------- circuit context ----------


def test_a_race_never_contributes_to_its_own_circuit_history():
    races = []
    for rnd, gap in ((1, 2.0), (2, 4.0), (3, 100.0)):
        r = frame([{"LapNumber": 1, "GapToAhead": gap}])
        r["Round"] = rnd
        races.append(r)
    out = circuit_context(pd.concat(races, ignore_index=True)).sort_values("Round")
    assert pd.isna(out.iloc[0]["circuit_median_gap_history"])  # nothing earlier exists
    assert out.iloc[1]["circuit_median_gap_history"] == pytest.approx(2.0)
    assert out.iloc[2]["circuit_median_gap_history"] == pytest.approx(3.0)  # mean(2, 4), not 100


def test_circuit_history_is_per_circuit():
    a = frame([{"LapNumber": 1, "GapToAhead": 2.0}])
    a["Round"] = 1
    b = frame([{"LapNumber": 1, "GapToAhead": 9.0}])
    b["Round"] = 2
    b["EventName"] = "Other GP"
    c = frame([{"LapNumber": 1, "GapToAhead": 3.0}])
    c["Round"] = 3
    out = circuit_context(pd.concat([a, b, c], ignore_index=True)).sort_values("Round")
    assert out.iloc[2]["circuit_median_gap_history"] == pytest.approx(2.0)  # ignores Other GP


# ---------- teammate ----------


def test_teammate_features_identify_the_car_in_front_of_its_own_garage():
    df = frame(
        [
            {"DriverId": "a", "TeamId": "t1", "Position": 3, "GapToLeader": 10.0},
            {"DriverId": "b", "TeamId": "t1", "Position": 5, "GapToLeader": 18.0},
        ]
    )
    df["LapNumber"] = 7
    out = teammate_reference(df).set_index("DriverId")
    assert out.loc["a", "ahead_of_teammate"] == 1
    assert out.loc["b", "ahead_of_teammate"] == 0
    assert out.loc["a", "gap_to_teammate"] == pytest.approx(-8.0)


def test_a_driver_without_a_teammate_on_track_gets_missing_not_zero():
    df = frame([{"DriverId": "a", "TeamId": "t1", "Position": 1}])
    df["LapNumber"] = 7
    out = teammate_reference(df)
    assert pd.isna(out.loc[0, "gap_to_teammate"])


# ---------- lapped ----------


def test_being_at_the_gap_cap_is_flagged_separately_from_the_gap_value():
    df = frame([{"LapNumber": 1, "GapToLeader": 180.0}, {"LapNumber": 2, "GapToLeader": 100.0}])
    out = lapped_state(df).sort_values("LapNumber").reset_index(drop=True)
    assert out.loc[0, "at_gap_cap"] == 1 and out.loc[1, "at_gap_cap"] == 0


# ---------- gap dynamics ----------


def test_gap_deltas_measure_change_over_past_laps():
    df = one_driver(5, GapToAhead=[5.0, 4.0, 3.0, 2.0, 1.0])
    out = gap_dynamics(df).sort_values("LapNumber").reset_index(drop=True)
    assert pd.isna(out.loc[0, "ahead_delta_1"])
    assert out.loc[1, "ahead_delta_1"] == pytest.approx(-1.0)
    assert out.loc[3, "ahead_delta_3"] == pytest.approx(-3.0)


def test_closing_rate_and_laps_to_catch_are_consistent():
    df = one_driver(4, GapToAhead=[9.0, 8.0, 7.0, 6.0])
    out = gap_dynamics(df).sort_values("LapNumber").reset_index(drop=True)
    assert out.loc[3, "closing_rate_ahead"] == pytest.approx(1.0)  # 3s over 3 laps
    assert out.loc[3, "laps_to_catch_ahead"] == pytest.approx(6.0)


def test_a_driver_losing_ground_is_never_predicted_to_catch_up():
    df = one_driver(4, GapToAhead=[1.0, 2.0, 3.0, 4.0])
    out = gap_dynamics(df).sort_values("LapNumber").reset_index(drop=True)
    assert out.loc[3, "closing_rate_ahead"] < 0
    assert out.loc[3, "laps_to_catch_ahead"] == 50.0  # the cap, not a negative or infinite value


def test_gap_dynamics_do_not_use_future_laps():
    before = gap_dynamics(one_driver(4, GapToAhead=[5.0, 4.0, 3.0, 2.0]))
    after = gap_dynamics(one_driver(4, GapToAhead=[5.0, 4.0, 3.0, 99.0]))
    cols = ["ahead_delta_1", "ahead_delta_3", "closing_rate_ahead", "laps_to_catch_ahead"]
    pd.testing.assert_frame_equal(
        before.head(3)[cols].reset_index(drop=True), after.head(3)[cols].reset_index(drop=True)
    )


def test_one_drivers_laps_never_leak_into_another_drivers_deltas():
    df = pd.concat(
        [
            one_driver(3, GapToAhead=[5.0, 4.0, 3.0]).assign(DriverId="a"),
            one_driver(3, GapToAhead=[50.0, 40.0, 30.0]).assign(DriverId="b"),
        ],
        ignore_index=True,
    )
    out = gap_dynamics(df)
    first_b = out[(out.DriverId == "b") & (out.LapNumber == 1)]
    assert pd.isna(first_b["ahead_delta_1"].iloc[0])


# ---------- assembly ----------


def test_build_reports_every_column_it_added():
    df = pd.concat([one_driver(5).assign(DriverId=d) for d in ("a", "b")], ignore_index=True)
    out, numeric, categorical = build(df, ["F1", "F2", "F3"])
    for column in numeric + categorical:
        assert column in out.columns, column
    assert "circuit" in categorical


def test_build_rejects_an_unknown_set():
    with pytest.raises(ValueError, match="unknown feature set"):
        build(frame([{"LapNumber": 1}]), ["F9"])


def test_build_keeps_every_original_row():
    df = pd.concat([one_driver(5).assign(DriverId=d) for d in ("a", "b")], ignore_index=True)
    out, _, _ = build(df, ["F1", "F2", "F3"])
    assert len(out) == len(df)


def test_a_lapped_car_is_distinguished_from_one_that_is_merely_far_behind():
    """Gaps are capped at 180s, so a car three laps down and one that had a slow stop both read
    180.0. The flag separates the sentinel from the measurement."""
    df = frame(
        [
            {"DriverId": "a", "LapNumber": 1, "Position": 1, "GapToLeader": 0.0},
            {"DriverId": "b", "LapNumber": 1, "Position": 2, "GapToLeader": 180.0},
            {"DriverId": "c", "LapNumber": 1, "Position": 3, "GapToLeader": 20.0},
        ]
    )
    out = lapped_state(df).set_index("DriverId")
    assert out.loc["b", "at_gap_cap"] == 1 and out.loc["b", "is_lapped"] == 1
    assert out.loc["c", "at_gap_cap"] == 0 and out.loc["c", "is_lapped"] == 0


def test_position_share_is_relative_to_the_cars_still_running():
    df = frame(
        [{"DriverId": d, "LapNumber": 1, "Position": i + 1, "GapToLeader": float(i)} for i, d in enumerate("abcd")]
    )
    out = lapped_state(df).set_index("DriverId")
    assert out.loc["a", "cars_running"] == 4
    assert out.loc["d", "position_share"] == pytest.approx(1.0)
    assert out.loc["b", "position_share"] == pytest.approx(0.5)


# ---------- F4: identity and past record ----------


def entries(rows: list[dict]) -> pd.DataFrame:
    """One lap row per (race, driver) is enough to exercise the rate logic."""
    base = {
        "Season": 2024,
        "LapNumber": 1,
        "Position": 1,
        "GapToLeader": 0.0,
        "GapToAhead": np.nan,
        "GapToBehind": 1.0,
        "TyreLife": 5.0,
        "OwesStop": 0,
        "PitThisLap": 0,
        "LapTimeRel": 1.0,
        "PaceRel3": 1.0,
        "is_sc": 0,
        "is_vsc": 0,
        "is_red": 0,
        "EventName": "Test GP",
        "FinishPosition": 1,
        "won": 0,
        "podium": 0,
    }
    return pd.DataFrame([{**base, **r} for r in rows])


def test_identity_reaches_the_model_as_a_categorical():
    df = entries([{"Round": 1, "DriverId": "max_verstappen", "TeamId": "red_bull"}])
    out, numeric, categorical = build(df, ["F4"])
    assert "driver_id" in categorical and "team_id" in categorical
    assert out.loc[0, "driver_id"] == "max_verstappen"
    assert "driver_id" not in numeric


def test_a_win_rate_counts_only_earlier_races():
    """Round 3's rate must be built from rounds 1 and 2, never from round 3 itself."""
    df = entries(
        [
            {"Round": 1, "DriverId": "a", "TeamId": "t", "won": 1, "FinishPosition": 1},
            {"Round": 2, "DriverId": "a", "TeamId": "t", "won": 0, "FinishPosition": 5},
            {"Round": 3, "DriverId": "a", "TeamId": "t", "won": 1, "FinishPosition": 1},
        ]
    )
    out = identity_and_history(df).sort_values("Round").reset_index(drop=True)
    assert pd.isna(out.loc[0, "driver_won_rate"])  # nothing earlier exists
    assert out.loc[1, "driver_won_rate"] == pytest.approx(1.0)  # round 1 only
    assert out.loc[2, "driver_won_rate"] == pytest.approx(0.5)  # rounds 1 and 2, not 3


def test_a_debutant_has_no_record_rather_than_a_borrowed_one():
    """2026 put three rookies on the grid; they must not inherit someone else's history."""
    df = entries(
        [
            {"Round": 1, "DriverId": "veteran", "TeamId": "t", "won": 1, "FinishPosition": 1},
            {"Round": 2, "DriverId": "rookie", "TeamId": "t", "won": 0, "FinishPosition": 15},
        ]
    )
    out = identity_and_history(df).set_index("DriverId")
    assert pd.isna(out.loc["rookie", "driver_won_rate"])
    assert out.loc["rookie", "driver_races_so_far"] == 0


def test_the_team_record_accumulates_across_its_two_drivers():
    df = entries(
        [
            {"Round": 1, "DriverId": "a", "TeamId": "t", "won": 1, "FinishPosition": 1},
            {"Round": 1, "DriverId": "b", "TeamId": "t", "won": 0, "FinishPosition": 4},
            {"Round": 2, "DriverId": "a", "TeamId": "t", "won": 0, "FinishPosition": 3},
        ]
    )
    out = identity_and_history(df)
    later = out[(out.Round == 2)].iloc[0]
    assert later["team_races_so_far"] == 2  # both cars from round 1
    assert later["team_won_rate"] == pytest.approx(0.5)


def test_a_later_win_cannot_raise_an_earlier_races_rate():
    early = identity_and_history(
        entries(
            [
                {"Round": 1, "DriverId": "a", "TeamId": "t", "won": 0, "FinishPosition": 9},
                {"Round": 2, "DriverId": "a", "TeamId": "t", "won": 0, "FinishPosition": 8},
            ]
        )
    )
    late = identity_and_history(
        entries(
            [
                {"Round": 1, "DriverId": "a", "TeamId": "t", "won": 0, "FinishPosition": 9},
                {"Round": 2, "DriverId": "a", "TeamId": "t", "won": 1, "FinishPosition": 1},
            ]
        )
    )
    cols = ["driver_won_rate", "driver_mean_finish", "driver_races_so_far"]
    pd.testing.assert_frame_equal(early.head(1)[cols].reset_index(drop=True), late.head(1)[cols].reset_index(drop=True))


def test_pit_cost_uses_the_measured_lane_time_not_a_dead_proxy():
    """An earlier version read LapTimeRel on the in-lap, which is always missing because
    LapTimeRel is defined only for clean laps and an in-lap is never one. The column came out
    empty for every row and the model silently trained on one feature fewer."""
    df = one_driver(5, PitThisLap=[0, 1, 0, 0, 0], PitLaneTime=[np.nan, 23.5, np.nan, np.nan, np.nan])
    out = pit_cost(df).sort_values("LapNumber").reset_index(drop=True)
    assert out["last_pit_cost"].notna().any(), "the feature is empty for every row"
    assert pd.isna(out.loc[1, "last_pit_cost"]), "the in-lap cannot know its own stop time"
    assert out.loc[2, "last_pit_cost"] == pytest.approx(23.5)
    assert out.loc[4, "last_pit_cost"] == pytest.approx(23.5)


def test_pit_cost_is_compared_with_that_circuits_history():
    """A pit lane runs 18s at one circuit and 24s at another, so raw seconds confuse a slow stop
    with a long pit lane."""
    rounds = []
    for rnd, lane in ((1, 20.0), (2, 20.0), (3, 26.0)):
        r = one_driver(3, PitThisLap=[0, 1, 0], PitLaneTime=[np.nan, lane, np.nan])
        r["Round"] = rnd
        rounds.append(r)
    out = pit_cost(pd.concat(rounds, ignore_index=True))
    third = out[(out.Round == 3) & (out.LapNumber == 3)].iloc[0]
    assert third["last_pit_cost_vs_circuit"] == pytest.approx(6.0)  # 26 against a 20s history


def test_a_race_with_no_recorded_lane_time_still_produces_the_columns():
    df = one_driver(3, PitThisLap=[0, 1, 0], PitLaneTime=[np.nan, np.nan, np.nan])
    out = pit_cost(df)
    assert "last_pit_cost" in out.columns and out["last_pit_cost"].isna().all()
    assert list(out["laps_since_pit"]) == [0, 0, 1]


def test_the_history_window_forgets_races_beyond_its_length():
    """The point of the window. A driver who won every one of 12 early races and then stopped
    winning must not still be scored as a winner: with RECENT_RACES=10, the wins fall out."""
    from features import RECENT_RACES

    wins, droughts = 12, RECENT_RACES + 2
    rows = [{"Round": i + 1, "DriverId": "alpha", "TeamId": "ateam", "won": 1} for i in range(wins)]
    rows += [{"Round": wins + i + 1, "DriverId": "alpha", "TeamId": "ateam", "won": 0} for i in range(droughts)]
    out, _, _ = build(entries(rows), ["F4"])
    rate = out.sort_values("Round")["driver_won_rate"].to_numpy()

    assert rate[wins] == pytest.approx(1.0), "the race right after the winning streak should still see it"
    assert rate[-1] == pytest.approx(0.0), "after RECENT_RACES winless races the streak must be gone"


def test_the_window_never_reaches_into_the_current_race():
    """Forgetting must not come at the cost of leaking: round N still sees only rounds < N."""
    rows = [{"Round": r, "DriverId": "alpha", "TeamId": "ateam", "won": 1 if r == 3 else 0} for r in range(1, 5)]
    out, _, _ = build(entries(rows), ["F4"])
    by_round = out.set_index("Round")["driver_won_rate"]
    assert pd.isna(by_round.loc[1]), "the first race has no prior record at all"
    assert by_round.loc[3] == pytest.approx(0.0), "round 3 must not see its own win"
    assert by_round.loc[4] == pytest.approx(1 / 3), "round 4 sees one win in rounds 1-3"


def test_experience_stays_cumulative_rather_than_windowed():
    """A race count is not a pace estimate; capping it at the window would be wrong."""
    from features import RECENT_RACES

    rows = [{"Round": r, "DriverId": "alpha", "TeamId": "ateam"} for r in range(1, RECENT_RACES + 6)]
    out, _, _ = build(entries(rows), ["F4"])
    assert out.sort_values("Round")["driver_races_so_far"].max() == RECENT_RACES + 4


def test_the_two_halves_of_f4_partition_it_exactly():
    """F4 is split so the damage it does can be attributed to identity or to history. If a
    column added to F4 later reached neither half, or both, the split would stop being an
    experiment and start being a different feature set."""
    from features import ADDED, CATEGORICAL

    assert sorted(ADDED["F4H"] + ADDED["F4I"]) == sorted(ADDED["F4"])
    assert not set(ADDED["F4H"]) & set(ADDED["F4I"])
    assert CATEGORICAL["F4I"] == CATEGORICAL["F4"]
    assert CATEGORICAL["F4H"] == []


def test_the_history_half_carries_no_identity_column():
    df = entries([{"Round": r, "DriverId": "alpha", "TeamId": "ateam"} for r in range(1, 4)])
    _, numeric, categorical = build(df, ["F4H"])
    assert categorical == []
    assert "driver_id" not in numeric and "team_id" not in numeric
    assert "driver_won_rate" in numeric


def test_the_identity_half_carries_no_history_column():
    df = entries([{"Round": r, "DriverId": "alpha", "TeamId": "ateam"} for r in range(1, 4)])
    _, numeric, categorical = build(df, ["F4I"])
    assert sorted(categorical) == ["driver_id", "team_id"]
    assert numeric == []
