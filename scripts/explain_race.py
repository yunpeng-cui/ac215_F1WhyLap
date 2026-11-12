"""Explain one race, lap by lap, with any of the three candidate models.

This is the offline half of the design: the replay path, where every snapshot's explanation is
generated ahead of time. The live path differs only in that the snapshots arrive one at a time -
which is the reason this script walks the race forwards one lap at a time and never looks at the
rest of it, even though the whole race sits in the dataframe.

The model is fitted on races strictly earlier than the one being explained, exactly as in the
backtest and through the same factories, so what is explained here is a model that could really
have been running at the time.

    uv run --project src/model-trainer python scripts/explain_race.py \
        <root>/processed/v0.4 --season 2024 --round 20 --model ebm --features F1 \
        --driver VER --out <root>/explanations

Without `--driver` it explains whoever is leading the win probability at each lap, which is the
number a viewer is most likely to be looking at.
"""

from __future__ import annotations

import argparse
import gzip
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1] / "src" / "model-trainer"
sys.path.insert(0, str(ROOT))

import backtest  # noqa: E402
from explain import (  # noqa: E402
    evidence,
    explain_change,
    explain_level,
    render,
    render_level,
    scorer_for,
    shap_summary,
)
from explain.shap_view import plain  # noqa: E402

DRIVER_COLUMN = "DriverId"
# 3: every pack carries `shap`, all inputs' SHAP parts grouped into viewer factors
EXPLANATION_VERSION = 3
# The artifact and this script fit the same model from the same data, so the probabilities
# should agree to floating point. The tolerance is for the parquet round-trip, not for drift.
PROBABILITY_TOLERANCE = 1e-6
# Inputs a viewer can check against a timing screen; see live_explain.LEGIBLE.
LEGIBLE = (
    "Position",
    "GapToLeader",
    "GapToAhead",
    "TyreLife",
    "Compound",
    "Stops",
    "PitThisLap",
    "LapsRemaining",
    "is_sc",
    "is_vsc",
)


def fit_before(df: pd.DataFrame, numeric, categorical, config, order: int):
    """A model trained only on races earlier than this one, through the backtest's own factory."""
    train = df[df.order < order]
    if train.empty:
        raise SystemExit("no earlier races to train on")
    factory = backtest.FACTORIES[config.model]
    model = factory(numeric, categorical, config)
    weights = backtest.sample_weights(train["order"], order - 1, config, train["Season"])
    groups = train["_snapshot"].to_numpy() if getattr(model, "needs_groups", False) else None
    kwargs = {}
    if groups is not None:
        kwargs["groups"] = groups
    if weights is not None:
        kwargs["sample_weight"] = weights
    if getattr(model, "needs_race_order", False):
        kwargs["order"] = train["order"].to_numpy()
    model.fit(train[numeric + categorical], train["won"], **kwargs)
    return model, int(train.groupby(backtest.RACE_KEY).ngroups)


def explain(args) -> int:
    df = pd.read_parquet(args.data / "inrace.parquet")
    meta = json.loads((args.data / "_meta_inrace.json").read_text(encoding="utf-8"))
    # The explanation has to describe the configuration that would actually be deployed, which
    # is the one the sweep selected - not the library defaults.
    config = backtest.Config(
        model=args.model,
        features=tuple(args.features),
        seed=args.seed,
        params=json.loads(args.params) if args.params else {},
    )
    frame, numeric, categorical = backtest.prepare_features(df, meta, config, verbose=False, cache=args.feature_cache)

    races = backtest.race_index(frame)
    frame = frame.merge(races, on=backtest.RACE_KEY, how="left")
    frame["_snapshot"] = frame.groupby(backtest.SNAPSHOT, sort=False).ngroup().to_numpy()

    target = races[(races.Season == args.season) & (races.Round == args.round)]
    if target.empty:
        raise SystemExit(f"{args.season} round {args.round} is not in this dataset")
    order = int(target.iloc[0]["order"])

    model, trained_on = fit_before(frame, numeric, categorical, config, order)
    scorer = scorer_for(model, numeric + categorical)
    version = f"{args.model}+{'+'.join(('F0', *args.features))}@{meta.get('version', args.data.name)}"

    race = frame[frame.order == order].sort_values(backtest.SNAPSHOT)
    laps = sorted(race["LapNumber"].unique())
    print(f"{args.season} round {args.round}: {len(laps)} laps, model fitted on {trained_on} earlier races")

    expected = load_expected(args.verify_against, args.season, args.round)
    wanted = [args.driver] if args.driver else None
    as_of = datetime.now(UTC).isoformat(timespec="seconds")

    packs: dict[str, list] = {}
    checked = mismatched = 0
    previous = previous_rows = None
    for lap in laps:
        rows = race[race["LapNumber"] == lap].reset_index(drop=True)
        drivers = [str(d) for d in rows[DRIVER_COLUMN]]
        scored = scorer.score(rows, drivers)
        scored.verify()

        if expected is not None:
            checked, mismatched = compare(scored, expected, int(lap), checked, mismatched)

        for who in wanted or drivers:
            if who not in scored.drivers:
                continue
            level = explain_level(scored, who)
            keys = (args.season, args.round, int(lap))
            if previous is None or who not in previous.drivers:
                # The first lap a car appears on has no move to explain. It still has a
                # standing picture, which is what a viewer opening the page on lap 1 needs -
                # the first version returned nothing at all here.
                pack = {
                    "season": int(args.season),
                    "round": int(args.round),
                    "lap": int(lap),
                    "as_of": as_of,
                    "model_version": version,
                    "driver": who,
                    "level": level.to_dict(),
                }
            else:
                change = explain_change(previous, scored, who)
                carried = [term for term, _z, _p in change.driver_features.top(5)]
                columns = [c for c in dict.fromkeys([*LEGIBLE, *carried]) if c in rows.columns]
                pack = evidence(
                    keys,
                    version,
                    as_of,
                    change,
                    level,
                    before_row=row_for(previous_rows, who),
                    after_row=row_for(rows, who),
                    observed_columns=columns,
                )
            pack["shap"] = shap_summary(scored, who, None if "blocks" not in pack else change, version)
            packs.setdefault(who, []).append(pack)
            if args.verbose and (wanted or who == scored.drivers[int(scored.z.argmax())]):
                print("")
                print(f"lap {int(lap)}  {who}")
                changed = render(pack, args.language) if "blocks" in pack else []
                for line in changed + render_level(pack, args.language):
                    print(f"  {line}")
                for line in plain(pack, args.language):
                    print(f"  [plain] {line}")
        previous, previous_rows = scored, rows

    if expected is not None:
        verdict = "match" if mismatched == 0 else f"{mismatched} MISMATCHED"
        print(f"against {args.verify_against.name}: {checked} probabilities checked, {verdict}")
        if mismatched:
            raise SystemExit("the explanation was produced by a different model than the artifact it explains")

    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        stem = f"{args.season}-{args.round:02d}-{args.model}"
        body = {
            "season": int(args.season),
            "round": int(args.round),
            "model": args.model,
            "modelVersion": version,
            "language": args.language,
            "explanationVersion": EXPLANATION_VERSION,
            # The check travels with the file it describes. Left in a terminal it is a claim
            # nobody downstream can confirm, so a reader has to be told the match is unverified
            # even when it was verified - which is the weaker and less useful true statement.
            "verification": {
                "against": args.verify_against.name if args.verify_against else None,
                "checked": checked,
                "matched": checked - mismatched,
                "tolerance": PROBABILITY_TOLERANCE,
                # Refitting from the same configuration and reproducing every published number
                # is an empirical check. It is not the same object, and a page that merges the
                # two into one sentence is claiming provenance it does not have.
                "sameFittedObject": False,
                "method": "refit from the same configuration and training cut",
            },
            "drivers": dict(packs.items()),
        }
        # Gzipped. A pack is around 9.8 MB of JSON and 1.5 MB compressed, the demo image copies
        # the whole artifact tree into itself, and covering 2024-2026 means roughly 180 of them:
        # 1.8 GB in the image uncompressed against 270 MB this way. `indent=1` is kept because it
        # costs almost nothing once compressed and the file is still meant to be readable with
        # `zcat`. The API reads either form; see EXPLANATION_SUFFIXES in main.py.
        written = args.out / f"{stem}.json.gz"
        with gzip.open(written, "wt", encoding="utf-8") as handle:
            json.dump(body, handle, ensure_ascii=False, indent=1)
        total = sum(len(v) for v in packs.values())
        print(f"{total} explanations over {len(packs)} drivers -> {written}")
    return 0


def row_for(frame, driver: str):
    hit = frame[frame[DRIVER_COLUMN].astype(str) == driver]
    return None if hit.empty else hit.iloc[-1]


def load_expected(path, season: int, rnd: int):
    """The probabilities the page will actually show, from the published artifact.

    Checking that the configuration matches is not enough: two runs with the same parameters can
    still differ, and an explanation of a different model than the one on screen is worse than
    no explanation. So the numbers themselves are compared.
    """
    if path is None:
        return None
    frame = pd.read_parquet(path / "predictions.parquet")
    frame = frame[(frame.Season == season) & (frame.Round == rnd)]
    if frame.empty:
        raise SystemExit(f"{path.name} has nothing for {season} round {rnd}")
    return frame.set_index(["LapNumber", "DriverId"])["win_prob"]


def compare(scored, expected, lap: int, checked: int, mismatched: int) -> tuple[int, int]:
    import numpy as np

    mine = np.exp(scored.z - scored.z.max())
    mine = mine / mine.sum()
    for driver, value in zip(scored.drivers, mine, strict=True):
        key = (lap, driver)
        if key not in expected.index:
            continue
        checked += 1
        if abs(float(expected.loc[key]) - float(value)) > PROBABILITY_TOLERANCE:
            mismatched += 1
            if mismatched <= 3:
                print(f"  lap {lap} {driver}: artifact {float(expected.loc[key]):.6f} vs here {value:.6f}")
    return checked, mismatched


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("data", type=Path)
    parser.add_argument("--season", type=int, required=True)
    parser.add_argument("--round", type=int, required=True)
    parser.add_argument("--model", default="ebm", choices=sorted(backtest.FACTORIES))
    parser.add_argument("--features", nargs="*", default=["F1"])
    parser.add_argument("--driver", default=None, help="default: whoever leads the probability")
    parser.add_argument("--language", default="en")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--feature-cache", type=Path, default=None, help="shared with the sweeps")
    parser.add_argument("--params", default=None, help='JSON, e.g. {"n_estimators": 100}')
    parser.add_argument(
        "--verify-against",
        type=Path,
        default=None,
        help="an artifact directory; refuses to write if its probabilities disagree",
    )
    parser.add_argument("--verbose", action="store_true")
    return explain(parser.parse_args())


if __name__ == "__main__":
    raise SystemExit(main())
