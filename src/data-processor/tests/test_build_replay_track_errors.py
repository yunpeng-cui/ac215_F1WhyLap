"""How `build_replay_track` refuses a session it cannot build, which is not a detail.

`backfill_replay_assets` imports `build` and wraps every race in `except Exception`, so that one
unusable session is recorded as a failure and the rest of the season still gets built and
published. That only works if the refusals are ordinary exceptions.

They were `SystemExit` for a while, which derives from BaseException and therefore walks straight
through that handler. On 2026-11-12 the 2025 and 2026 track runs both died on the first session
they could not build and took 44 races of finished work with them, because the process never
reached the publish step. These tests exist so that cannot come back by someone reaching for the
shortest way to abort.

The reruns with this fix in place name the two sessions concerned, and they are ordinary bad
data rather than anything to repair in this code: 2025 round 6 (Miami) has no lap 1 to anchor
the replay clock on, and 2026 round 6 (Monaco) has no position samples on its fastest lap. Miami
is the same session the processor already excludes from the training table for having 35% of its
lap rows without tyre data - one broken session, two independent symptoms.
"""

import ast
import sys
import types
from pathlib import Path

import pytest

PROCESSOR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROCESSOR))

# `build_replay_track` imports the collector's HTTP client at module scope, which pulls in httpx -
# a dependency of the collector and not of this package. None of what is tested here touches the
# network, so a stand-in is enough and keeps the test beside the module it is about.
_stub = types.ModuleType("openf1_client")
_stub.OpenF1Client = object
sys.modules.setdefault("openf1_client", _stub)

import build_replay_track  # noqa: E402

SOURCE = (PROCESSOR / "build_replay_track.py").read_text(encoding="utf-8")


def test_the_refusal_is_catchable_by_except_exception():
    assert issubclass(build_replay_track.UnbuildableSession, Exception)
    # Explicit, because `SystemExit` is also a class and `except Exception` is what the caller
    # actually writes. A refusal that is only a BaseException is invisible to it.
    assert not issubclass(build_replay_track.UnbuildableSession, SystemExit)


def test_nothing_inside_the_module_raises_system_exit_except_the_cli():
    """`main` may exit non-zero; `build` and everything it calls may not.

    Checked against the syntax tree rather than by running a bad session, because the point is
    that no *future* refusal takes the shortcut either, and there are four of them already.
    """
    tree = ast.parse(SOURCE)
    offenders = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef) or node.name == "main":
            continue
        for inner in ast.walk(node):
            if (
                isinstance(inner, ast.Raise)
                and isinstance(inner.exc, ast.Call)
                and isinstance(inner.exc.func, ast.Name)
                and inner.exc.func.id == "SystemExit"
            ):
                offenders.append(f"{node.name}:{inner.lineno}")
    assert not offenders, (
        f"these raise SystemExit outside the CLI: {offenders}. `backfill_replay_assets` catches "
        "Exception per race so one bad session does not erase the inventory; SystemExit is a "
        "BaseException and goes straight past it."
    )


def test_a_session_with_no_usable_lap_raises_rather_than_exits():
    with pytest.raises(build_replay_track.UnbuildableSession):
        build_replay_track.build_centreline(location={}, laps=[], step_m=5.0)


def test_a_fastest_lap_with_too_few_samples_raises_rather_than_exits():
    # One lap that looks usable, and a position feed with nothing in the window it names.
    laps = [{"driver_number": 1, "lap_number": 7, "lap_duration": 90.0, "date_start": "2026-01-01T00:00:00+00:00"}]
    with pytest.raises(build_replay_track.UnbuildableSession) as refusal:
        build_replay_track.build_centreline(location={1: []}, laps=laps, step_m=5.0)
    # The message names the count, which is what told us 2026 round 6 had none at all.
    assert "0 position samples" in str(refusal.value)


def test_laps_from_fastf1_are_put_on_openf1s_clock(tmp_path):
    import pandas as pd
    from build_replay_track import UnbuildableSession, laps_from_fastf1

    fastf1 = pd.DataFrame({
        "DriverNumber": ["1", "1", "1"], "LapNumber": [1.0, 2.0, 3.0],
        "LapStartTime": [100.0, 190.0, 280.0], "LapTime": [90.0, 90.0, 90.0], "PitOutTime": [None, None, None],
    })  # fmt: skip
    path = tmp_path / "laps.parquet"
    fastf1.to_parquet(path)
    # OpenF1 only has lap 3, at 12:04:40 - so the session clock starts at 12:00:00
    openf1 = [{"driver_number": 1, "lap_number": 3, "date_start": "2025-05-04T12:04:40+00:00", "lap_duration": 90}]
    laps = laps_from_fastf1(str(path), openf1)
    assert [lap["lap_number"] for lap in laps] == [1, 2, 3]
    assert laps[0]["date_start"].startswith("2025-05-04T12:01:40")
    # two sources whose clocks disagree are refused rather than averaged
    openf1.append({"driver_number": 1, "lap_number": 2, "date_start": "2025-05-04T12:03:30+00:00", "lap_duration": 90})
    with pytest.raises(UnbuildableSession, match="disagree"):
        laps_from_fastf1(str(path), openf1)
