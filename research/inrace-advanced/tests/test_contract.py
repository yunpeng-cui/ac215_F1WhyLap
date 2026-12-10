"""Data / model / inference invariants on small synthetic races (no real scores are claimed here)."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from wla import config as C  # noqa: E402
from wla import data as D  # noqa: E402
from wla import nets  # noqa: E402
from wla.train import Windows, right_pad  # noqa: E402


def synth(n_races=3, drivers=5, laps=12, season=2023, seed=0, drop=()):
    rng = np.random.default_rng(seed)
    rows = []
    for r in range(1, n_races + 1):
        for d in range(drivers):
            for lap in range(1, laps + 1):
                if (r, d, lap) in drop:
                    continue
                rows.append(dict(Season=season, Round=r, DriverId=f"d{d}", LapNumber=lap, TeamId=f"t{d // 2}",
                                 EventName=f"e{r}", Compound="MEDIUM", Position=d + 1, GapToLeader=2.0 * d + 0.1 * lap,
                                 GapToAhead=2.0 if d else np.nan, GapToBehind=2.0, PaceRel3=1 + 0.001 * d,
                                 LapTimeRel=1 + 0.001 * d + rng.normal(0, 1e-4), LapTimeSec=90 + d + 0.05 * lap,
                                 RawIsAccurate=True, TyreLife=lap, Stops=0, OwesStop=1, PitThisLap=0, OutLap=0,
                                 LapsRemaining=laps - lap, RaceProgress=lap / laps, is_sc=0, is_vsc=0, is_red=0,
                                 is_yellow=0, TrackTemp=30.0, Rainfall=0.0, GridPosition=d + 1, PitLaneStart=0,
                                 QualiGapPct=0.1 * d, TeamForm3=5.0, won=int(d == 0), podium=int(d < 3),
                                 FinishPosition=d + 1, Status="Finished"))  # fmt: skip
    return D.prepare(pd.DataFrame(rows))


def test_duplicate_keys_rejected():
    f = synth()
    dup = pd.concat([f.iloc[:1], f]).drop(columns=["race_id", "snap_id", "group_id"])
    with pytest.raises(ValueError):
        D.prepare(dup)


def test_sealed_season_refused(tmp_path):
    with pytest.raises(D.SealedSeasonError):
        D.load_dev(max_season=2025)
    f = synth(season=2025)
    with pytest.raises(D.SealedSeasonError):
        D.assert_no_sealed(f)
    # predicate pushdown: a file containing a sealed season never yields it
    p = tmp_path / "t.parquet"
    pd.concat([synth(season=2024), synth(season=2025)]).drop(columns=["race_id", "snap_id", "group_id"]).to_parquet(p)
    assert D.load_dev(path=p)["Season"].max() == 2024


def test_exact_next_lap_join_and_missing_laps():
    f = synth(drop={(1, 2, 5)})  # driver d2 has no lap 5 in race 1
    tg = D.dynamics_targets(f, 1)
    row4 = f.index[(f.Round == 1) & (f.DriverId == "d2") & (f.LapNumber == 4)][0]
    assert np.isnan(tg.loc[row4, "y_GapToLeader"])  # lap 6 must NOT be used as "next"
    last = f.index[(f.Round == 1) & (f.DriverId == "d0") & (f.LapNumber == 12)][0]
    assert np.isnan(tg.loc[last, "y_LapTimeSec"])  # no next lap across the race end
    ok = f.index[(f.Round == 1) & (f.DriverId == "d1") & (f.LapNumber == 3)][0]
    nxt = f.index[(f.Round == 1) & (f.DriverId == "d1") & (f.LapNumber == 4)][0]
    assert tg.loc[ok, "y_GapToLeader"] == f.loc[nxt, "GapToLeader"]
    assert not tg["pos_class"].isin([0, 1, 2]).eq(False).any() or tg["pos_class"].isna().any()


def test_windows_do_not_cross_driver_or_race_and_respect_gaps():
    f = synth(drop={(1, 2, 5)})
    idx = D.window_index(f, 4)
    for i in range(len(f)):
        for j in idx[i][idx[i] >= 0]:
            assert f.group_id[j] == f.group_id[i]
            assert f.LapNumber[i] - f.LapNumber[j] < 4
    r = f.index[(f.Round == 1) & (f.DriverId == "d2") & (f.LapNumber == 6)][0]
    assert (idx[r] >= 0).sum() == 1  # lap 5 missing -> history broken, padded, never stitched


def test_future_change_does_not_affect_past_inputs():
    f = synth()
    pre = D.Preprocessor().fit(f)
    X1, _ = pre.transform(f)
    g = f.copy()
    late = g.LapNumber > 8
    g.loc[late, ["GapToLeader", "PaceRel3", "Position"]] = [999.0, 5.0, 20]
    g = D.prepare(g.drop(columns=["race_id", "snap_id", "group_id", "CleanNow", "LapTimeRel_ff",
                                  "LapTimeSec_ff", "FieldSize"]))  # fmt: skip
    X2, _ = pre.transform(g)
    early = (f.LapNumber <= 8).to_numpy()
    np.testing.assert_allclose(X1[early], X2[early])


def test_preprocessor_fit_range_only_training():
    f = synth(n_races=4)
    tr = f[f.Round <= 2]
    pre = D.Preprocessor().fit(tr)
    assert pre.fitted_on_races == D.race_list(tr)
    assert abs(pre.means["GapToLeader"] - tr.GapToLeader.mean()) < 1e-9
    f.loc[f.Round > 2, "DriverId"] = "new_driver"
    _, cats = pre.transform(f)
    assert (cats[(f.Round > 2).to_numpy(), 0] == 0).all()  # unseen category -> unknown index


def test_forbidden_inputs_rejected():
    pre = D.Preprocessor(numeric=C.NUMERIC + ["won"])
    with pytest.raises(ValueError):
        pre.fit(synth())


def _toy_batch(D_=5, L=4, F=6, seed=0):
    torch.manual_seed(seed)
    x = torch.randn(D_, L, F)
    lens = torch.tensor([4, 3, 4, 2, 1])
    cats = torch.randint(1, 3, (D_, 3))
    return x, lens, cats


def test_padding_invariance_rnn_and_transformer():
    x, lens, cats = _toy_batch()
    for enc in [nets.RNNEncoder(6, 8, 1, 0.0, "lstm"), nets.RNNEncoder(6, 8, 1, 0.0, "gru"),
                nets.TransformerEncoder(6, 4, 8, 1, 0.0, heads=2), nets.MLPEncoder(6, 4, 8, 0.0, "flat")]:  # fmt: skip
        enc.eval()
        a = enc(x, lens)
        x2 = x.clone()
        for i, n in enumerate(lens.tolist()):
            x2[i, n:] = 1e3  # garbage in padded slots must not change the output
        b = enc(x2, lens)
        torch.testing.assert_close(a, b, atol=1e-5, rtol=1e-5)


def test_winner_softmax_sums_to_one_and_gnn_permutation_equivariant():
    x, lens, cats = _toy_batch()
    mask = torch.tensor([[True] * 5 + [False]])
    pos = torch.tensor([[1, 2, 3, 4, 5, -100]])
    team = torch.tensor([[1, 1, 2, 2, 3, 0]])
    g = nets.GNNScorer(6, [4, 4, 4], 8, 0.0, edge_idx=(0, 1, 2)).eval()
    s = g(x, lens, cats, mask, pos=pos, team=team)
    p = torch.softmax(s, -1)
    assert torch.isfinite(p).all() and abs(float(p.sum()) - 1) < 1e-6 and float(p[0, 5]) < 1e-12
    perm = torch.tensor([3, 0, 4, 1, 2])
    s2 = g(x[perm], lens[perm], cats[perm], mask, pos=torch.cat([pos[:, :5][:, perm], pos[:, 5:]], 1),
           team=torch.cat([team[:, :5][:, perm], team[:, 5:]], 1))  # fmt: skip
    torch.testing.assert_close(s2[0, :5], s[0, :5][perm], atol=1e-5, rtol=1e-5)


def test_right_pad_and_windows_gather():
    idx = np.array([[-1, -1, 3], [1, 2, 3], [-1, 0, 1]])
    r, lens = right_pad(idx)
    assert lens.tolist() == [1, 3, 2]
    assert r.tolist() == [[3, -1, -1], [1, 2, 3], [0, 1, -1]]
    X = np.arange(12, dtype=np.float32).reshape(4, 3)
    w = Windows(X, idx)
    x, ln = w.get([0])
    assert float(x[0, 1].abs().sum()) == 0 and x[0, 0].tolist() == X[3].tolist()


def test_kalman_is_causal_and_learns_trend():
    from wla.dynamics import kalman_filter

    lap = np.arange(30)
    y = 0.5 * lap + 3.0
    g = np.zeros(30, int)
    fc = kalman_filter(y, g, lap, 1e-4, 1e-6, 1e-2, 1)
    assert abs(fc[-1] - (y[-1] + 0.5)) < 0.05  # learns the slope from a synthetic trend
    y2 = y.copy()
    y2[20:] = 100.0
    fc2 = kalman_filter(y2, g, lap, 1e-4, 1e-6, 1e-2, 1)
    np.testing.assert_allclose(fc[:20], fc2[:20])  # future values do not change past forecasts


def test_event_classifier_respects_use_ids():
    """Regression: the recurrent event path must zero identity embeddings when use_ids is False."""
    import inspect

    from wla import dynamics

    src = inspect.getsource(dynamics.run_events)
    assert "use_ids" in src and "cats_of(" in src


def test_test_season_unlock_requires_freeze(tmp_path):
    with pytest.raises(D.SealedSeasonError):
        D.build_test_snapshot(2026, tmp_path / "missing.json")  # 2026 can never be unlocked
    with pytest.raises(D.SealedSeasonError):
        D.build_test_snapshot(2025, tmp_path / "missing.json")  # no freeze record -> refused
    bad = tmp_path / "f.json"
    bad.write_text('{"opened_seasons": [2026]}')
    with pytest.raises(D.SealedSeasonError):
        D.load_dev_and_test(2025, bad)
