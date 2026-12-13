"""The time boundary: what is published at lap T must not depend on anything after lap T.

`lap <= current_lap` is not the boundary - drivers are on different laps at the same moment,
records arrive late, and records get revised - but it is the part of the boundary this package
can enforce on its own. The explanation layer is given two snapshots and nothing else, and these
tests hold it to that by constructing two futures and comparing what comes out of the past.

The stronger form, a point-in-time join on `event_time` and `available_at`, belongs to whatever
feeds snapshots in; it is written up in `docs/design/INTERPRETABILITY_DESIGN.md` and is not implemented
here. What is implemented is the property that makes that join worth doing: given the same
prefix, this layer is deterministic.
"""

import json

import numpy as np
import pandas as pd
import pytest
from ebm import EBMModel
from explain import evidence, explain_change, explain_level, scorer_for

NUMERIC = ["Position", "GapToLeader", "TyreLife"]
CATEGORICAL = ["Compound"]
COLUMNS = NUMERIC + CATEGORICAL
CHEAP = {"outer_bags": 1, "inner_bags": 0, "max_rounds": 30, "max_bins": 16, "learning_rate": 0.25}
CUTOFF = 6


def race(laps: int, seed: int, drivers: int = 8, extra: str | None = None):
    """A race whose first `CUTOFF` laps are fixed by the seed and whose later laps are not."""
    rows, won, lap_of, names = [], [], [], []
    for lap in range(laps):
        # Laps before the cutoff are drawn from a fixed stream, so two races built with
        # different seeds still share a byte-identical prefix.
        rng = np.random.default_rng(0 if lap < CUTOFF else seed + lap)
        running = list(range(drivers)) + ([drivers] if extra and lap >= CUTOFF else [])
        quality = rng.normal(size=len(running))
        for rank, who in enumerate(np.argsort(-quality)):
            rows.append(
                {
                    "Position": float(rank + 1),
                    "GapToLeader": float(rank) * 1.7,
                    "TyreLife": float((lap + who) % 25 + 1),
                    "Compound": ["SOFT", "MEDIUM", "HARD"][(lap + who) % 3],
                }
            )
            won.append(1 if rank == 0 else 0)
            lap_of.append(lap)
            names.append(extra if running[who] == drivers else f"DRV{running[who]:02d}")
    return pd.DataFrame(rows), np.array(won), np.array(lap_of), names


def packs_up_to(model, frame, won, lap_of, names, cutoff: int) -> list[dict]:
    """Every explanation the system would have published, walking forwards to `cutoff`."""
    scorer = scorer_for(model, COLUMNS)
    out, previous = [], None
    for lap in range(cutoff):
        mask = lap_of == lap
        rows = frame[mask].reset_index(drop=True)
        drivers = [n for n, keep in zip(names, mask, strict=True) if keep]
        scored = scorer.score(rows, drivers)
        if previous is not None:
            who = "DRV00"
            if who in previous.drivers and who in scored.drivers:
                change = explain_change(previous, scored, who)
                out.append(
                    evidence(
                        (2024, 20, lap),
                        "ebm@test",
                        "fixed-for-the-test",
                        change,
                        explain_level(scored, who),
                    )
                )
        previous = scored
    return out


@pytest.fixture(scope="module")
def model():
    frame, won, _lap_of, _names = race(laps=40, seed=1)
    return EBMModel(NUMERIC, CATEGORICAL, params=CHEAP).fit(frame[COLUMNS], won)


def test_two_different_futures_produce_the_same_past(model):
    """The test the design document calls the one that matters.

    Two races that agree before the cutoff and diverge after it - different later laps, a
    different winner, a different field - must produce byte-identical output for every snapshot
    at or before the cutoff. Comparing serialised packs rather than prose is deliberate: free
    text varies with sampling and would make the comparison meaningless.
    """
    one = race(laps=40, seed=11)
    other = race(laps=12, seed=99)
    left = packs_up_to(model, *one, cutoff=CUTOFF)
    right = packs_up_to(model, *other, cutoff=CUTOFF)
    assert left, "the test is vacuous if no snapshots were produced"
    assert json.dumps(left, sort_keys=True) == json.dumps(right, sort_keys=True)


def test_a_driver_who_only_exists_in_the_future_never_appears(model):
    """A canary. If anything downstream of the snapshot ever widened its own scope, a name that
    exists only after the cutoff would be the first thing to leak."""
    frame, won, lap_of, names = race(laps=40, seed=5, extra="CANARY")
    assert "CANARY" in names, "the canary has to be planted for the test to mean anything"
    text = json.dumps(packs_up_to(model, frame, won, lap_of, names, cutoff=CUTOFF))
    assert "CANARY" not in text


def test_the_cutoff_actually_changes_what_is_published(model):
    """Guards the guard: if the two futures were identical the invariance test would pass for
    the wrong reason, and so would the canary."""
    one = race(laps=40, seed=11)
    other = race(laps=40, seed=99)
    far = CUTOFF + 6
    left = packs_up_to(model, *one, cutoff=far)
    right = packs_up_to(model, *other, cutoff=far)
    assert json.dumps(left, sort_keys=True) != json.dumps(right, sort_keys=True)


def test_an_explanation_cannot_be_built_for_a_driver_absent_from_a_snapshot(model):
    """Better to refuse than to invent a before-state for a car that was not there."""
    frame, _won, lap_of, names = race(laps=10, seed=3)
    scorer = scorer_for(model, COLUMNS)

    def lap(number: int):
        mask = lap_of == number
        drivers = [n for n, keep in zip(names, mask, strict=True) if keep]
        return scorer.score(frame[mask].reset_index(drop=True), drivers)

    with pytest.raises(ValueError):
        explain_change(lap(0), lap(1), "NOT_RUNNING")
