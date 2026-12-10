import pytest
import train


def test_model_version_precedence(monkeypatch):
    monkeypatch.setenv("PRERACE_MODEL_VERSION", "legacy")
    monkeypatch.setenv("MODEL_VERSION", "preferred")
    assert train._version() == "preferred"


def test_model_version_legacy_fallback(monkeypatch):
    monkeypatch.delenv("MODEL_VERSION", raising=False)
    monkeypatch.setenv("PRERACE_MODEL_VERSION", "legacy")
    assert train._version() == "legacy"


def test_dvc_identity_does_not_claim_clean_input_match(tmp_path):
    repo = tmp_path
    pointer = repo / "data/processed.dvc"
    pointer.parent.mkdir(parents=True)
    pointer.write_text("outs:\n- md5: abc.dir\n  path: processed\n")
    identity = train._dvc_identity(repo)
    assert identity["dvc_md5"] == "abc.dir"
    assert identity["exact_input_match"] is False


def test_trainer_defaults_to_the_expanding_window(monkeypatch):
    monkeypatch.delenv("PRERACE_TRAINER", raising=False)
    assert train._trainer() == "expanding"
    monkeypatch.setenv("PRERACE_TRAINER", "frozen")
    assert train._trainer() == "frozen"
    monkeypatch.setenv("PRERACE_TRAINER", "weekly")
    with pytest.raises(ValueError):
        train._trainer()


def test_tracking_mode_rejects_unknown_value(monkeypatch):
    import prerace_tracking

    monkeypatch.setenv("PRERACE_WANDB_MODE", "unexpected")
    with pytest.raises(ValueError):
        prerace_tracking.mode()
