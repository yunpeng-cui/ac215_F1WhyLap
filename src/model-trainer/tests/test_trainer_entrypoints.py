"""Entry points and glue in the trainer package that had no tests before MS5.

* `train_inrace.train`      - the deployed v0.2 in-race model, fitted on a tiny synthetic table
* `correction`              - the per-driver offset study: the walk-forward, the paired score, main()
* `tracking`                - W&B logging for backtests, with a fake `wandb` (no account, no network)
* `prerace_tracking`        - the pre-race trainer's W&B modes, same fake
* `pipeline_log`            - the JSON lines Cloud Logging parses

Nothing here reads DVC data or talks to a service.
"""

from __future__ import annotations

import json
import sys
import types

import correction
import numpy as np
import pandas as pd
import pipeline_log
import prerace_tracking
import pytest
import tracking
import train_inrace

# ---------- a small processed in-race table ----------

FEATURES = ["Position", "GapToLeader", "TyreLife", "Compound"]


def inrace_table(seasons=(2022, 2023, 2024), rounds=4, drivers=4, laps=6, seed=0) -> pd.DataFrame:
    """Every driver-lap of a few short races. The leader usually wins, so a model has signal."""
    rng = np.random.default_rng(seed)
    rows = []
    for season in seasons:
        for rnd in range(1, rounds + 1):
            winner = 0 if rng.random() < 0.8 else 1
            for lap in range(1, laps + 1):
                for d in range(drivers):
                    rows.append({
                        "Season": season, "Round": rnd, "LapNumber": lap, "DriverId": f"d{d}", "Driver": f"D{d}",
                        "TeamName": f"T{d // 2}", "Position": d + 1, "GapToLeader": 1.5 * d + rng.random(),
                        "Compound": "SOFT" if lap < 4 else "HARD", "TyreLife": lap, "Stops": int(lap >= 4),
                        "RaceProgress": lap / laps, "won": int(d == winner), "podium": int(d < 3),
                        "FinishPosition": d + 1,
                    })  # fmt: skip
    return pd.DataFrame(rows)


# ---------- train_inrace ----------


def test_train_inrace_fits_two_models_and_writes_the_artifact(tmp_path, monkeypatch):
    src = tmp_path / "processed"
    src.mkdir()
    inrace_table().to_parquet(src / "inrace.parquet")
    (src / "_meta_inrace.json").write_text(json.dumps({"features": FEATURES, "categorical": ["Compound"]}))
    monkeypatch.setattr(train_inrace, "TEST_RACES", 4)

    metrics = train_inrace.train(str(src), str(tmp_path / "model"))

    assert metrics["test_races"] == 4 and metrics["train_races"] == 8
    assert set(metrics["test"]["by_stage"]) <= set(train_inrace.STAGES)
    assert 0 <= metrics["test"]["all"]["win_brier"]["model"] <= 1
    predictions = pd.read_parquet(tmp_path / "model" / "predictions.parquet")
    sums = predictions.groupby(train_inrace.SNAPSHOT)["win_prob"].sum()
    assert np.allclose(sums, 1.0)  # a distribution over the field on every lap
    assert set(predictions["split"]) == {"train", "test"}
    assert (tmp_path / "model" / "model.joblib").exists()


def test_train_inrace_main_logs_a_step(tmp_path, monkeypatch, capsys):
    src = tmp_path / "processed" / "vT"
    src.mkdir(parents=True)
    inrace_table().to_parquet(src / "inrace.parquet")
    (src / "_meta_inrace.json").write_text(json.dumps({"features": FEATURES, "categorical": ["Compound"]}))
    monkeypatch.setattr(train_inrace, "DATA_ROOT", str(tmp_path))
    monkeypatch.setattr(train_inrace, "DATA_VERSION", "vT")
    monkeypatch.setattr(train_inrace, "TEST_RACES", 4)
    train_inrace.main()
    events = [json.loads(line)["event"] for line in capsys.readouterr().out.splitlines() if line.startswith("{")]
    assert events[0] == "step_start" and events[-1] == "step_done"


def test_top_pick_accuracy_and_normalise():
    frame = inrace_table(seasons=(2024,), rounds=1, laps=1)
    frame["score"] = [0.9, 0.05, 0.03, 0.02]
    assert train_inrace.top_pick_accuracy(frame, "score") == frame.loc[0, "won"]
    capped = train_inrace.normalize(frame, pd.Series([2.0, 1.0, 1.0, 0.0]), 3)
    assert capped.max() <= 1.0


# ---------- correction: does driver identity add anything on top of the state model ----------


def corrected_frame(seasons=(2022, 2023, 2024), rounds=4, drivers=4, laps=8) -> pd.DataFrame:
    """Out-of-fold base predictions, flat, where driver d0 wins most races."""
    rows = []
    for season in seasons:
        for rnd in range(1, rounds + 1):
            winner = "d0" if rnd % 4 else "d1"
            for lap in range(1, laps + 1):
                for d in range(drivers):
                    rows.append({
                        "Season": season, "Round": rnd, "LapNumber": lap, "DriverId": f"d{d}",
                        "RaceProgress": lap / laps, "base_prob": 1.0 / drivers, "won": int(f"d{d}" == winner),
                        "base_from_races": 10, "TeamId": f"t{d // 2}",
                    })  # fmt: skip
    return pd.DataFrame(rows)


def test_walk_only_ever_fits_on_earlier_races():
    frame = corrected_frame()
    walked = correction.walk(frame, frame[frame.Season == 2024], sigma=0.4)
    assert set(walked.Season) == {2024}
    assert walked.groupby(["Season", "Round"])["fitted_on"].first().is_monotonic_increasing
    assert correction.walk(frame, frame[(frame.Season == 2022) & (frame.Round == 1)], 0.4).empty


def test_the_correction_learns_a_driver_who_wins_more_than_the_base_says():
    frame = corrected_frame()
    walked = correction.walk(frame, frame[frame.Season == 2024], sigma=0.8)
    d0 = walked[walked.DriverId == "d0"]
    assert (d0["corrected_prob"] > d0["base_prob"]).all()
    stats = correction.paired(walked)
    assert stats["races"] == 4 and stats["better"] >= 3
    late = correction.paired(walked, late=True)
    assert late["races"] == 4


def test_paired_with_too_few_races_has_no_t_statistic():
    frame = corrected_frame(seasons=(2024,), rounds=1).assign(corrected_prob=0.25)
    assert correction.paired(frame) == {"mean": 0.0, "t": 0.0, "better": 0, "races": 1}


def test_hierarchical_layer_shares_one_sigma():
    layer = correction.build_layer(0.5, hierarchical=True)
    assert layer.sigma_stage == pytest.approx(0.5 * correction.STAGE_RATIO)
    assert correction.build_layer(0.5, hierarchical=False).sigma == 0.5


@pytest.mark.parametrize("hierarchical", [False, True])
def test_correction_main_end_to_end(tmp_path, monkeypatch, capsys, hierarchical):
    data = tmp_path / "data"
    data.mkdir()
    pd.DataFrame({"Season": [2024]}).to_parquet(data / "inrace.parquet")
    (data / "_meta_inrace.json").write_text("{}")
    base = corrected_frame()

    def fake_run(df, meta, config, period, verbose, prepared):
        part = base[base.Season < 2024] if period == "pool" else base[base.Season == 2024]
        return part.rename(columns={"base_prob": "win_prob", "base_from_races": "train_races"})

    monkeypatch.setattr(correction, "prepare_features", lambda *a, **k: None)
    monkeypatch.setattr(correction, "run", fake_run)
    argv = ["correction", "--data", str(data), "--out", str(tmp_path / "out"), "--params", '{"l2": 0.1}']
    monkeypatch.setattr(sys, "argv", argv + (["--hierarchical"] if hierarchical else []))

    assert correction.main() == 0
    out = capsys.readouterr().out
    assert "chosen sigma" in out and "closing quarter" in out
    kind = "hier" if hierarchical else "driver"
    assert (tmp_path / "out" / f"correction-{kind}-condlogit-F1.csv").exists()
    assert (tmp_path / "out" / "teams-condlogit-F1.csv").exists() == hierarchical


def test_correction_main_stops_when_no_sigma_can_be_scored(tmp_path, monkeypatch):
    data = tmp_path / "data"
    data.mkdir()
    pd.DataFrame({"Season": [2024]}).to_parquet(data / "inrace.parquet")
    (data / "_meta_inrace.json").write_text("{}")
    one_season = corrected_frame(seasons=(2023, 2024))

    def fake_run(df, meta, config, period, verbose, prepared):
        part = one_season[one_season.Season == (2023 if period == "pool" else 2024)]
        return part.rename(columns={"base_prob": "win_prob", "base_from_races": "train_races"})

    monkeypatch.setattr(correction, "prepare_features", lambda *a, **k: None)
    monkeypatch.setattr(correction, "run", fake_run)
    monkeypatch.setattr(sys, "argv", ["correction", "--data", str(data)])
    assert correction.main() == 1  # the pool has one season, so there is nothing earlier to fit on


# ---------- a stand-in for the wandb package ----------


class FakeWandbRun:
    def __init__(self, **kwargs):
        self.kwargs, self.logged, self.summary, self.finished, self.artifacts = kwargs, [], {}, False, []
        self.url = "https://wandb.example/run/1"

    def log(self, payload):
        self.logged.append(payload)

    def log_artifact(self, artifact):
        self.artifacts.append(artifact)

    def finish(self):
        self.finished = True


class FakeArtifact:
    def __init__(self, name, type):
        self.name, self.files, self.references = name, [], []

    def add_file(self, path):
        self.files.append(path)

    def add_reference(self, uri):
        self.references.append(uri)


@pytest.fixture
def fake_wandb(monkeypatch):
    module = types.ModuleType("wandb")
    module.runs = []

    def init(**kwargs):
        run = FakeWandbRun(**kwargs)
        module.runs.append(run)
        return run

    module.init = init
    module.Table = lambda data, columns: {"data": data, "columns": columns}
    module.Artifact = FakeArtifact
    monkeypatch.setitem(sys.modules, "wandb", module)
    return module


# ---------- tracking (backtests) ----------


def test_run_is_a_no_op_without_wandb():
    run = tracking.Run(None)
    run.log({"x": 1})
    run.finish({"y": 2})
    assert run.url is None


def test_start_run_without_the_package_returns_a_no_op(monkeypatch):
    monkeypatch.setattr(tracking, "_wandb", lambda: None)
    assert tracking.start_run("x", {}).handle is None


def test_start_run_that_fails_to_connect_returns_a_no_op(monkeypatch, capsys, fake_wandb):
    def refuse(**kwargs):
        raise ConnectionError("offline")

    fake_wandb.init = refuse
    assert tracking.start_run("x", {}).handle is None
    assert "could not start a run" in capsys.readouterr().out


def test_log_run_sends_config_and_summary(fake_wandb):
    metrics = {"all": {"win_brier": {"model": 0.05, "baseline": 0.1}, "rows": 10, "races": 2}}
    manifest = {"config": {"model": "condlogit"}, "period": "test", "features": ["a", "b"], "seconds": 12,
                "metrics": metrics}  # fmt: skip
    url = tracking.log_run(manifest, name="r1", tags=["t"])
    run = fake_wandb.runs[-1]
    assert url == run.url and run.finished
    assert run.kwargs["config"]["n_features"] == 2 and run.kwargs["config"]["period"] == "test"
    assert run.summary["test/brier_win"] == 0.05 and run.summary["test/skill_win"] == pytest.approx(0.5)
    tracking.Run(run).log({"step": 1})
    assert run.logged == [{"step": 1}]


def test_backfill_logs_every_run_json(tmp_path, fake_wandb, capsys, monkeypatch):
    for name in ("a", "b"):
        (tmp_path / name).mkdir()
        (tmp_path / name / "run.json").write_text(json.dumps({"metrics": {}}))
    monkeypatch.setattr(sys, "argv", ["tracking", "--backfill", str(tmp_path)])
    assert tracking.main() == 0
    assert len(fake_wandb.runs) == 2


def test_backfill_says_what_it_found_instead(tmp_path, capsys):
    (tmp_path / "stray.txt").write_text("x")
    assert tracking.backfill(tmp_path) == 1
    assert "stray.txt" in capsys.readouterr().out
    assert tracking.backfill(tmp_path / "nope") == 1
    assert "does not exist" in capsys.readouterr().out


# ---------- prerace_tracking ----------


def prerace_report() -> dict:
    values = {k: 0.1 for k in ("mae", "rmse", "win_brier", "podium_brier", "winner_pick_accuracy",
                                "podium_overlap", "podium_exact")}  # fmt: skip
    calibration = {"win": [{"bin": "0-0.1", "count": 5, "predicted": 0.05, "observed": 0.0}]}
    return {
        "model_version": "prerace-test",
        "metrics": {"validation": {"original": {**values, "calibration": calibration}}},
    }


def test_prerace_tracking_disabled_by_default_does_nothing(monkeypatch, fake_wandb):
    monkeypatch.delenv("PRERACE_WANDB_MODE", raising=False)
    prerace_tracking.log_run(prerace_report(), "/tmp/x", {}, {})
    assert fake_wandb.runs == []


def test_prerace_tracking_online_needs_a_key(monkeypatch):
    monkeypatch.setenv("PRERACE_WANDB_MODE", "online")
    monkeypatch.delenv("WANDB_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="WANDB_API_KEY"):
        prerace_tracking.log_run(prerace_report(), "/tmp/x", {}, {})


@pytest.mark.parametrize("output, field", [("/models/prerace-test", "files"), ("gs://bucket/prerace", "references")])
def test_prerace_tracking_offline_logs_metrics_calibration_and_artifact(monkeypatch, fake_wandb, output, field):
    monkeypatch.setenv("PRERACE_WANDB_MODE", "offline")
    prerace_tracking.log_run(prerace_report(), output, {"seed": 1}, {"commit": "abc"})
    run = fake_wandb.runs[-1]
    assert run.kwargs["mode"] == "offline" and run.kwargs["config"]["provenance"] == {"commit": "abc"}
    assert run.logged[0]["validation/original/win_brier"] == 0.1
    assert run.logged[1]["calibration_metrics"]["columns"][0] == "bin"
    assert len(getattr(run.artifacts[0], field)) == 4 and run.finished


def test_prerace_tracking_refuses_a_missing_run_handle(monkeypatch, fake_wandb):
    monkeypatch.setenv("PRERACE_WANDB_MODE", "offline")
    fake_wandb.init = lambda **kwargs: None
    with pytest.raises(RuntimeError, match="no run handle"):
        prerace_tracking.log_run(prerace_report(), "/tmp/x", {}, {})


# ---------- pipeline_log ----------


def test_pipeline_log_start_done_and_failure(capsys):
    with pipeline_log.monitored_step("unit", v=1) as summary:
        summary["rows"] = 2
    with pytest.raises(KeyError), pipeline_log.monitored_step("unit"):
        raise KeyError("x")
    events = [json.loads(line) for line in capsys.readouterr().out.splitlines()]
    assert [e["event"] for e in events] == ["step_start", "step_done", "step_start", "step_failed"]
    assert events[1]["rows"] == 2 and events[3]["severity"] == "ERROR"
    assert pipeline_log.null_share(pd.DataFrame({"a": [None, 1]}), ["a", "b"]) == {"a": 0.5}


# ---------- train.py: the pre-race release entry point (both trainers, provenance, refusals) ----------


@pytest.fixture
def prerace_release(tmp_path, monkeypatch):
    import train

    source = tmp_path / "processed" / "vT"
    source.mkdir(parents=True)
    pd.DataFrame({"Season": [2024], "Round": [1]}).to_parquet(source / "prerace.parquet")
    monkeypatch.setenv("DATA_ROOT", str(tmp_path))
    monkeypatch.setenv("DATA_VERSION", "vT")
    monkeypatch.setenv("MODEL_VERSION", "prerace-test")
    monkeypatch.setenv("PRERACE_WANDB_MODE", "disabled")
    monkeypatch.setattr(train, "_git", lambda command: "abc123" if command[0] == "rev-parse" else "")
    return train, tmp_path / "models" / "prerace-test"


def test_train_main_expanding_copies_outputs_and_writes_provenance(prerace_release, monkeypatch):
    import train_prerace_expanding

    train, output = prerace_release
    monkeypatch.delenv("PRERACE_TRAINER", raising=False)

    def fake_expanding(argv):
        out = argv[argv.index("--out") + 1]
        import os

        os.makedirs(out, exist_ok=True)
        open(os.path.join(out, "metrics.json"), "w").write("{}")

    monkeypatch.setattr(train_prerace_expanding, "main", fake_expanding)
    train.main()
    assert (output / "metrics.json").exists()
    provenance = json.loads((output / "provenance.json").read_text())
    assert provenance["trainer"] == "train_prerace_expanding.py"
    assert provenance["git"]["commit"] == "abc123" and provenance["git"]["dirty"] is False
    assert provenance["input"]["sha256"]
    with pytest.raises(FileExistsError):
        train.main()  # a release is never overwritten


def test_train_main_frozen_writes_features_and_logs(prerace_release, monkeypatch):
    import train_prerace

    train, output = prerace_release
    monkeypatch.setenv("PRERACE_TRAINER", "frozen")

    def fake_train(raw, out):
        import os

        os.makedirs(out, exist_ok=True)
        return {"metrics": {}}

    monkeypatch.setattr(train_prerace, "train", fake_train)
    train.main()
    assert json.loads((output / "features.json").read_text())["features"] == train_prerace.FEATURES
    assert (output / "provenance.json").exists()


def test_train_main_needs_its_input(prerace_release, monkeypatch, tmp_path):
    train, _ = prerace_release
    monkeypatch.setenv("DATA_VERSION", "missing")
    monkeypatch.delenv("PRERACE_INPUT", raising=False)
    with pytest.raises(FileNotFoundError):
        train.main()
    monkeypatch.setenv("PRERACE_INPUT", str(tmp_path / "nowhere.parquet"))
    with pytest.raises(FileNotFoundError, match="nowhere"):
        train.main()
