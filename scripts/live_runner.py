"""The live pipeline: collect, process, predict, publish - once a lap, on a laptop.

    fit  -> {ARTIFACT_ROOT}/inrace-live/{model.joblib, manifest.json}
    run  -> {ARTIFACT_ROOT}/live/{session_key}/snapshot.json

This is the glue, so it owns no feature logic and no model definition of its own. It imports the
collector's accumulator, the processor's `process_race` and the trainer's feature sets and model
factory, which is the point: every number served during a race is produced by the same code that
produced the training table (ADR-012). A second implementation of any of it is how a live model
starts quietly disagreeing with its own evaluation.

The shape of a tick:

    poll OpenF1  ->  SQLite accumulator  ->  the seven raw tables  ->  process_race(live=True)
                 ->  feature sets        ->  model                 ->  normalise per lap
                 ->  snapshot.json

`process_race` recomputes the whole race so far every time rather than updating incrementally.
Measured at 0.5-2 s against a 90 s lap, which is what makes the simple thing affordable.

Run it against a finished session with `--replay` to rehearse: OpenF1 serves live and historical
through the same endpoints, so the only difference is which clock the poller reads.
"""

import argparse
import json
import os
import sys
import time
from datetime import datetime, timedelta, timezone

import joblib
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
for package in ("data-collector", "data-processor", "model-trainer"):
    sys.path.insert(0, os.path.join(REPO, "src", package))

import entry_list  # noqa: E402
import features as feature_sets  # noqa: E402
import live_tables  # noqa: E402
import live_track  # noqa: E402
import process_inrace  # noqa: E402
from live_session import ReplayPoller, RestPoller, SessionStore, location_window  # noqa: E402
from openf1_client import OpenF1Client  # noqa: E402
from train_inrace import make_model  # noqa: E402

try:
    # The three candidate models and their explanations, owned by the trainer. Optional on
    # purpose: this file is the glue, and the glue failing to import is not a reason for a race
    # to go unrecorded. Without it the runner serves the single logistic model it always has,
    # says so in the payload, and the page draws one curve instead of three.
    import live_explain  # noqa: E402
except Exception as _exc:  # noqa: BLE001 - a broken trainer module must not stop a session
    print(f"[models] live_explain unavailable ({_exc!r}); serving the single logistic model")
    live_explain = None

# `openf1_client` loads the repository's `.env` on import, so the credentials and the data roots
# below are in place by the time this runs. See `openf1_client.load_env` for why that matters.
ARTIFACT_ROOT = os.getenv("WHYLAP_ARTIFACT_ROOT", os.path.join(REPO, "data", "artifacts"))
DATA_ROOT = os.getenv("DATA_ROOT", os.path.join(REPO, "data"))
MODEL_DIR = os.path.join(ARTIFACT_ROOT, "inrace-live")
# F0+F1: the only feature set measured so far that beats the leader baseline late in a race.
FEATURE_SETS = ["F1"]
# One request covers the whole field for this long. 60 s of twenty cars is ~580 KB,
# so this bounds both the response size and how far a rehearsal can jump per tick.
LOCATION_WINDOW_S = 120
# What share of the cars still running must have completed a lap before that lap's probabilities
# are published as history. See `history_payload`.
SETTLED_SHARE = 0.9
# How many times to retry moving a published file into place. See `publish`.
PUBLISH_ATTEMPTS = 5
# The model whose number is served as the bare `winProbability`, for everything written before
# there were three of them: the timing tower, the driver card, the running order and the replay's
# lap DTO all read a scalar. The three-model values sit beside it under `winProbabilityBy`.
PRIMARY_MODEL = "condlogit"
# What the single logistic model is called when `live_explain` is not available. It is a real
# model id in the payload, so the page can say which one it is drawing rather than going silent.
FALLBACK_MODEL = "logreg"
# One moment of one race: the set of rows that compete with each other and therefore the set the
# probabilities are normalised across. The conditional logit is fitted on it too - its likelihood
# is a softmax over the cars in a lap - so the same grouping has to reach the trainer.
SNAPSHOT = ["Season", "Round", "LapNumber"]


# ---------- the model ----------


def columns_for(df: pd.DataFrame, meta: dict) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Apply the feature sets and return the frame with the numeric and categorical columns."""
    categorical = list(meta["categorical"])
    numeric = [c for c in meta["features"] if c not in categorical]
    out, extra_numeric, extra_categorical = feature_sets.build(df, FEATURE_SETS)
    numeric += [c for c in extra_numeric if c not in numeric]
    categorical += [c for c in extra_categorical if c not in categorical]
    return out, numeric, categorical


def fit(processed: str, before_season: int, before_round: int) -> str:
    """Train on every race before the one about to run, and save the fitted pipeline.

    This is the expanding window the backtest measures, collapsed to a single cut: everything
    earlier is training data, the race about to start is the thing being predicted. Fitting here
    rather than shipping the backtest's per-race models keeps one artifact to serve and one set
    of columns to line up.
    """
    meta = json.load(open(os.path.join(processed, "_meta_inrace.json"), encoding="utf-8"))
    df = pd.read_parquet(os.path.join(processed, "inrace.parquet"))
    earlier = df[(df["Season"] < before_season) | ((df["Season"] == before_season) & (df["Round"] < before_round))]
    if earlier.empty:
        raise SystemExit(f"no races before {before_season} round {before_round} in {processed}")

    frame, numeric, categorical = columns_for(earlier, meta)
    models = {}
    for label in ("won", "podium"):
        model = make_model(numeric, categorical)
        model.fit(frame[numeric + categorical], frame[label])
        models[label] = model

    os.makedirs(MODEL_DIR, exist_ok=True)
    joblib.dump(
        {"models": models, "numeric": numeric, "categorical": categorical}, os.path.join(MODEL_DIR, "model.joblib")
    )

    # The three candidates, fitted on the same rows and the same columns as the model above. They
    # are saved separately rather than folded into `model.joblib` so that a runner built before
    # they existed still loads, and so that a failure here costs the extra curves and nothing else.
    model_ids = [FALLBACK_MODEL]
    if live_explain is not None:
        try:
            # Which rows share a lap. The conditional logit cannot be fitted without it, and it
            # splits groups by scanning for runs of equal values - so every row of one lap has
            # to sit together in the table. Sorted explicitly rather than relying on the
            # processor to emit them that way: if the order ever changes, nearly every group
            # degenerates to a single row and the model trains on nonsense *silently*, with no
            # error and no warning, only scores that stop meaning anything.
            # Checked on the 2026-10-30 fit: 11,276 snapshots, 11,276 runs, median run 19 cars.
            ordered = frame.sort_values(SNAPSHOT, kind="stable").reset_index(drop=True)
            groups = ordered.groupby(SNAPSHOT, sort=False).ngroup().to_numpy()
            bundles = live_explain.fit_all(ordered, numeric, categorical, groups=groups)
            live_explain.save_bundles(bundles, MODEL_DIR)
            model_ids = [str(k) for k in bundles]
            print(f"[fit] three-model bundle: {', '.join(model_ids)}")
        except Exception as exc:  # noqa: BLE001
            print(f"[fit] fitting the three candidates failed ({exc!r}); the single model is still usable")

    manifest = {
        "modelId": "inrace-live",
        "builtAt": datetime.now(timezone.utc).isoformat(),
        "modelIds": model_ids,
        "featureSets": FEATURE_SETS,
        "featuresVersion": getattr(feature_sets, "FEATURES_VERSION", None),
        "f4Variant": getattr(feature_sets, "F4_VARIANT", None),
        "trainedOn": {
            "rows": int(len(earlier)),
            "races": int(earlier.groupby(["Season", "Round"]).ngroups),
            "upTo": f"{before_season} round {before_round} (exclusive)",
        },
        "numeric": numeric,
        "categorical": categorical,
        "dataVersion": meta.get("version"),
    }
    json.dump(manifest, open(os.path.join(MODEL_DIR, "manifest.json"), "w", encoding="utf-8"), indent=2)
    print(f"[fit] {len(earlier)} rows, {manifest['trainedOn']['races']} races -> {MODEL_DIR}")
    return MODEL_DIR


def load_model() -> dict:
    path = os.path.join(MODEL_DIR, "model.joblib")
    if not os.path.exists(path):
        raise SystemExit(f"no live model at {path}; run `live_runner.py fit` first")
    bundle = joblib.load(path)
    bundle["bundles"], bundle["degradedReason"] = load_bundles()
    bundle["modelIds"] = [str(k) for k in bundle["bundles"]] if bundle["bundles"] else [FALLBACK_MODEL]
    print(f"[run] models: {', '.join(bundle['modelIds'])}", flush=True)
    return bundle


def load_bundles() -> tuple[dict | None, str]:
    """The three candidate models, and why they are missing when they are.

    An artifact fitted before `live_explain` existed is not an error and must not be treated as
    one: a session is worth recording with one model, and the alternative is a page that says
    nothing at all because the second-best option was unavailable.

    The reason is carried into the payload rather than only printed, because a silent fallback is
    worse than a crash - a crash gets looked at, a quiet degradation does not. The page says
    outright that it is running on one model and what went wrong.
    """
    if live_explain is None:
        return None, "the trainer's live_explain module could not be imported"
    try:
        return live_explain.load_bundles(MODEL_DIR), ""
    # Deliberately `Exception` and not `BaseException`: the loader used to raise `SystemExit` for
    # a missing bundle, which this had to catch to fall back at all. It raises FileNotFoundError
    # and ValueError now, so the wide catch can go - and should, because it also swallowed
    # KeyboardInterrupt, and the one thing an operator must always be able to do to a program
    # following a live race is stop it.
    except Exception as exc:  # noqa: BLE001
        print(f"[models] no three-model bundle in {MODEL_DIR} ({exc}); serving the single model", flush=True)
        return None, str(exc)


def normalise(prob: pd.Series, total: int) -> pd.Series:
    """Scale a field's probabilities to sum to 1 (win) or 3 (podium), none above 100% (ADR-005).

    Applied to the assembled snapshot - one row per car - rather than per lap number. Live, the
    newest lap often holds a single car: the leader has crossed the line and nobody else has yet.
    Normalising *that* lap divides the leader by himself and reports 100%, which is how a leader
    briefly showed certainty every few laps in rehearsal. The snapshot is a full field, the same
    cardinality every lap has in training, so it is the right denominator.
    """
    total_prob = float(prob.sum())
    if total_prob <= 0:
        return prob
    return (prob / total_prob * total).clip(upper=1.0)


# ---------- one tick ----------


def predict(frame: pd.DataFrame, bundle: dict) -> pd.DataFrame:
    numeric, categorical = bundle["numeric"], bundle["categorical"]
    missing = [c for c in numeric + categorical if c not in frame.columns]
    for column in missing:
        frame[column] = pd.NA
    design = frame[numeric + categorical]
    frame = frame.copy()
    # Raw model output here; the scaling happens once the field is assembled, in
    # `snapshot_payload`, because that is the set of rows that has to add up.
    frame["win_raw"] = bundle["models"]["won"].predict_proba(design)[:, 1]
    frame["podium_raw"] = bundle["models"]["podium"].predict_proba(design)[:, 1]
    if missing:
        frame.attrs["missing_features"] = missing
    return frame


def multi_prob(frame: pd.DataFrame, bundle: dict, groups, target: str) -> dict:
    """Each candidate model's probability for these rows, normalised within `groups`.

    `groups` says which rows make up one field: the lap number when the whole history is being
    scored, a single constant when the assembled snapshot is. The adapter does the normalising,
    so ADR-005's arithmetic lives in one place rather than being re-implemented here per model.

    Returns an empty dict when there are no candidate bundles, which the callers read as "serve
    the single model only". It also returns an empty dict when the adapter raises: a model that
    breaks mid-race costs the extra curves, not the session.
    """
    bundles = bundle.get("bundles")
    if not bundles or frame.empty:
        return {}
    try:
        out = live_explain.predict_all(frame, bundles, groups, target=target)
    except Exception as exc:  # noqa: BLE001
        print(f"  [models] predict_all({target}) failed ({exc!r}); single model this tick", flush=True)
        return {}
    return {str(name): pd.Series(values, index=frame.index) for name, values in out.items()}


def explanations(frame: pd.DataFrame, bundle: dict, driver: str, payload: dict, lap: int) -> dict:
    """Why each model has this driver where it has him, and what moved since the lap before.

    Both laps go over together because half the question is about change, and a change needs
    both of its ends. The lap explained is the newest *settled* one - the same lap the curve
    stops at - because a lap only the leader has completed has no field to be explained against.
    """
    bundles = bundle.get("bundles")
    if not bundles or not driver or not lap:
        return {}
    now = frame[frame["LapNumber"] == lap]
    previous = frame[frame["LapNumber"] == lap - 1]
    if now.empty or driver not in set(now["DriverId"].astype(str)):
        return {}
    # The sentences name every car they mention, so they are built against the race codes rather
    # than the Ergast ids: "NOR" is what the timing tower, the chart and the television all say,
    # and "max_verstappen" in the middle of a sentence is a database key leaking into prose.
    column = "Driver" if "Driver" in now.columns else "DriverId"
    named = str(now.loc[now["DriverId"].astype(str) == driver, column].iloc[0])
    try:
        packs = live_explain.explain_all(
            now,
            previous if not previous.empty else None,
            bundles,
            named,
            (int(payload["season"]), int(payload["round"]), int(lap)),
            datetime.now(timezone.utc).isoformat(),
            driver_column=column,
            # Stated rather than left to the renderer's default. These sentences are stored in the
            # snapshot and read later by the page, by whatever is cached and by the agent, so the
            # language has to be decided where they are produced - translating at the edge would
            # leave every one of those holding the other language.
            language="en",
        )
    except Exception as exc:  # noqa: BLE001
        print(f"  [models] explain_all failed ({exc!r}); publishing probabilities without reasons", flush=True)
        return {}
    return {
        str(name): {"pack": body.get("pack"), "lines": [str(line) for line in body.get("lines") or []]}
        for name, body in packs.items()
        if isinstance(body, dict)
    }


def settled_laps(frame: pd.DataFrame) -> tuple[list[int], int]:
    """The laps the field has actually finished, and how many cars are still running.

    The median gap between the first and last car over the same line is 113 s - longer than a lap
    - so the newest lap or two always hold a partial field. Normalising a lap that holds one car
    divides the leader by himself and draws a 100% spike that never happened.

    A car still running is one that completed a lap recently. Without that, a retirement on lap 1
    would hold the whole chart back for the rest of the afternoon: that car never completes
    another lap, so no later lap would ever look full.
    """
    latest = int(frame["LapNumber"].max())
    last_lap = frame.groupby("DriverId")["LapNumber"].max()
    running = int((last_lap >= latest - 2).sum()) or 1
    counts = frame.groupby("LapNumber")["DriverId"].nunique()
    return sorted(int(lap) for lap, cars in counts.items() if cars >= SETTLED_SHARE * running), running


def snapshot_payload(frame: pd.DataFrame, payload: dict, report: dict, coverage: dict, bundle: dict) -> dict:
    """The field as it stands, in the shape the replay's lap DTO already uses (ADR-002 allowlist).

    One row per car, each at *its own* most recent completed lap, rather than everybody at the
    leader's lap. Measured across `raw/v0.3`, the gap between the first and last car to finish the
    same lap number is 113 s at the median, and every race leaves about ten cars a lap or more
    down - so filtering to the leader's lap drops half the grid from the page (ADR-012).

    The cost is that ADR-005's per-lap normalisation no longer holds exactly across the rows
    shown: they come from slightly different laps. The rows that differ are the lapped cars,
    whose win probability is negligible, and `probabilitySum` reports the total so the deviation
    is visible rather than silent.
    """
    lap = int(frame["LapNumber"].max())
    current = (
        frame.sort_values("LapNumber")
        .groupby("DriverId", as_index=False)
        .tail(1)
        # Timing-tower order: more laps completed is ahead; within a lap, by position.
        .sort_values(["LapNumber", "Position"], ascending=[False, True])
        .reset_index(drop=True)
    )
    current["win_prob"] = normalise(current["win_raw"], 1)
    current["podium_prob"] = normalise(current["podium_raw"], 3)

    # The assembled field is one field, so it is one group - the same denominator `normalise`
    # uses above, reached through the adapter so that all three models are scaled identically.
    one_field = [0] * len(current)
    win_by = multi_prob(current, bundle, one_field, "won")
    podium_by = multi_prob(current, bundle, one_field, "podium")
    model_ids = [str(name) for name in win_by] or [FALLBACK_MODEL]
    primary = PRIMARY_MODEL if PRIMARY_MODEL in win_by else model_ids[0]
    if win_by:
        # The scalars follow the highlighted model, so the tower, the track map and the chart
        # never disagree about the same car in the same moment.
        current["win_prob"] = win_by[primary]
    if primary in podium_by:
        current["podium_prob"] = podium_by[primary]

    def clean(value):
        if value is None or (isinstance(value, float) and pd.isna(value)):
            return None
        return value.item() if hasattr(value, "item") else value

    drivers = []
    for order, row in enumerate(current.itertuples(index=True), start=1):
        drivers.append(
            {
                "order": order,
                "lap": clean(row.LapNumber),
                "lapsDown": int(lap - int(row.LapNumber)),
                "driverId": str(row.DriverId),
                "code": str(row.Driver),
                "team": str(getattr(row, "TeamName", "")),
                "position": clean(row.Position),
                "grid": clean(getattr(row, "GridPosition", None)),
                "gapToLeader": clean(getattr(row, "GapToLeader", None)),
                "compound": clean(getattr(row, "Compound", None)),
                "tyreLife": clean(getattr(row, "TyreLife", None)),
                "stops": clean(getattr(row, "Stops", None)),
                "winProbability": clean(row.win_prob),
                "podiumProbability": clean(row.podium_prob),
                # All three models, every tick, whichever one is highlighted. The switch on the
                # page changes which line is drawn solid; it does not change what is computed.
                "winProbabilityBy": {name: clean(values.loc[row.Index]) for name, values in win_by.items()},
                "podiumProbabilityBy": {name: clean(values.loc[row.Index]) for name, values in podium_by.items()},
            }
        )

    # The car the models are explaining: the one they rate highest, which is not always the one
    # leading on the road - and when the two differ, that gap is the interesting part. Taken
    # across all three rather than from the highlighted one, so that switching models does not
    # move the explanation to a different driver; the three disagree about the level far more
    # than about the order.
    if not len(current):
        favourite = ""
    elif win_by:
        favourite = live_explain.leader({k: v.to_numpy() for k, v in win_by.items()}, current["DriverId"].astype(str))
    else:
        favourite = str(current.loc[current["win_prob"].idxmax(), "DriverId"])
    # Explained at the newest lap the whole field has finished - the lap the curve stops at.
    # The lap in progress usually holds one car, and one car has no field to be explained against.
    settled, _running = settled_laps(frame)
    return {
        "sessionKey": payload["sessionKey"],
        "season": payload["season"],
        "round": payload["round"],
        "eventName": payload.get("eventName", ""),
        "lap": lap,
        "totalLaps": payload["totalLaps"],
        "updatedAt": datetime.now(timezone.utc).isoformat(),
        "drivers": drivers,
        "probabilitySum": round(float(current["win_prob"].sum()), 4),
        # How many different lap numbers the shown field spans. One means everybody is on the
        # same lap; more means the field is strung out and some cars are a lap or more down.
        "lapsSpanned": int(current["LapNumber"].nunique()),
        "quality": {
            k: v
            for k, v in report.items()
            if k in ("rows_out", "drivers", "green_laps", "unmatched_share", "weather_missing_share")
        },
        "coverage": coverage,
        # Which models are running. All of them are, every tick; the page switches which is
        # highlighted. `primaryModel` is the one the bare `winProbability` above belongs to.
        "models": model_ids,
        "primaryModel": primary,
        "podiumModels": [str(name) for name in podium_by],
        # Said outright rather than left to be inferred from a one-entry `models` list. A page
        # that quietly shows one model where three were promised looks exactly like a page that
        # is working, and nobody goes looking for a problem they cannot see.
        "degraded": not win_by,
        "degradedReason": (
            "" if win_by
            else bundle.get("degradedReason") or "the three-model bundle scored nothing this tick"
        ),
        "explainedDriver": favourite,
        "explainedLap": settled[-1] if settled else 0,
        "explanations": explanations(frame, bundle, favourite, payload, settled[-1] if settled else 0),
        # Labels never exist live; saying so keeps anything downstream from looking for them.
        "hasOutcome": False,
    }


def publish(path: str, body: dict) -> None:
    """Write a JSON file so that a reader never sees it half-written.

    The write goes to a temporary file and is then moved into place, which is atomic. On Windows
    the move fails outright if a reader happens to have the destination open - the API serves
    these files on a timer, so that is purely a matter of timing - and the whole tick was being
    lost to it, which is a lap missing from the page. Measured once in a 40-tick rehearsal.
    """
    tmp = f"{path}.tmp"
    with open(tmp, "w", encoding="utf-8") as handle:
        json.dump(body, handle)
    for attempt in range(PUBLISH_ATTEMPTS):
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == PUBLISH_ATTEMPTS - 1:
                raise
            time.sleep(0.1)


def note(out_dir: str, payload: dict, reason: str, store: SessionStore) -> None:
    """Say that this session is being collected, even on a tick that produced nothing to score.

    Without it the only evidence a collector exists is a snapshot, so "nobody is collecting" and
    "collecting a session that has not produced a lap" look identical - and the page says the
    first, which is false. At Mexico FP3 that was wrong for the entire hour: OpenF1 published no
    laps at all, the page showed the *previous* session's frozen data, and the banner said WhyLap
    was not recording while the collector was polling happily every fifteen seconds.

    Deliberately not written as `snapshot.json`: an empty snapshot would become the newest one the
    API finds and would replace a real session's with nothing.
    """
    try:
        os.makedirs(out_dir, exist_ok=True)
        publish(os.path.join(out_dir, "collecting.json"), {
            "sessionKey": payload["sessionKey"],
            "eventName": payload.get("eventName", ""),
            "updatedAt": datetime.now(timezone.utc).isoformat(),
            "reason": reason,
            "rows": {name: store.count(name) for name in ("laps", "position", "drivers", "weather")},
        })  # fmt: skip
    except Exception as exc:  # noqa: BLE001 - a status file must never take a session off the air
        print(f"  [tick] could not write the collecting note: {exc!r}", flush=True)


def history_payload(frame: pd.DataFrame, payload: dict, bundle: dict) -> dict:
    """Every car's probability at every lap the field has actually finished.

    The snapshot is one moment; a viewer watching a race wants the shape of the argument, which
    only a curve shows. This costs nothing extra to produce: `process_race` recomputes the whole
    race on every tick, so the earlier laps are already scored and in hand - they were simply
    being thrown away.

    Each lap is normalised across its own field, which is what ADR-005 asks for and what training
    did. The snapshot normalises the assembled field instead, and only because its newest lap is
    partial - and partial laps are exactly what this drops.
    """
    latest = int(frame["LapNumber"].max())
    settled, running = settled_laps(frame)

    drivers = []
    model_ids, primary = [FALLBACK_MODEL], FALLBACK_MODEL
    if settled:
        rows = frame[frame["LapNumber"].isin(settled)].copy()
        rows["win_prob"] = rows.groupby("LapNumber")["win_raw"].transform(lambda s: normalise(s, 1))
        rows["podium_prob"] = rows.groupby("LapNumber")["podium_raw"].transform(lambda s: normalise(s, 3))
        # One group per lap, which is the grouping ADR-005 defines and the one training used.
        laps_as_groups = rows["LapNumber"].to_numpy()
        win_by = multi_prob(rows, bundle, laps_as_groups, "won")
        podium_by = multi_prob(rows, bundle, laps_as_groups, "podium")
        if win_by:
            model_ids = [str(name) for name in win_by]
            primary = PRIMARY_MODEL if PRIMARY_MODEL in win_by else model_ids[0]
            rows["win_prob"] = win_by[primary]
        if primary in podium_by:
            rows["podium_prob"] = podium_by[primary]
        for driver_id, group in rows.sort_values("LapNumber").groupby("DriverId"):
            drivers.append(
                {
                    "driverId": str(driver_id),
                    "code": str(group["Driver"].iloc[-1]),
                    "team": str(group["TeamName"].iloc[-1]) if "TeamName" in group else "",
                    "laps": [int(v) for v in group["LapNumber"]],
                    "win": [round(float(v), 5) for v in group["win_prob"]],
                    "podium": [round(float(v), 5) for v in group["podium_prob"]],
                    # The same laps, scored by each candidate. The page draws all of them and
                    # highlights one, so a viewer can see where the three disagree.
                    "winBy": {
                        name: [round(float(v), 5) for v in values.loc[group.index]]
                        for name, values in win_by.items()
                    },
                    "podiumBy": {
                        name: [round(float(v), 5) for v in values.loc[group.index]]
                        for name, values in podium_by.items()
                    },
                }
            )
    return {
        "sessionKey": payload["sessionKey"],
        "eventName": payload.get("eventName", ""),
        "lap": latest,
        "totalLaps": payload["totalLaps"],
        # The chart stops here, which is deliberately short of the latest lap. Saying so lets the
        # page explain the gap instead of looking like it has fallen behind.
        "settledThroughLap": settled[-1] if settled else 0,
        "carsRunning": running,
        "updatedAt": datetime.now(timezone.utc).isoformat(),
        "models": model_ids,
        "primaryModel": primary,
        "podiumModels": [str(name) for name in podium_by] if settled else [],
        "drivers": drivers,
    }


def tick(
    store: SessionStore,
    entry: pd.DataFrame,
    payload: dict,
    bundle: dict,
    out_dir: str,
    session: dict | None,
    verbose: bool = True,
) -> dict | None:
    # Nothing has happened yet. Before a session starts there are no laps, and the session clock
    # is anchored on the first lap's timestamp - so building the tables raises, and a perfectly
    # healthy collector waiting for cars to go out logs an exception every fifteen seconds that
    # is indistinguishable from a real failure. Say what is actually true instead.
    if not store.count("laps"):
        note(out_dir, payload, "no lap has been recorded yet", store)
        if verbose:
            print("  [tick] no laps yet; waiting for the session to start", flush=True)
        return None
    tables = live_tables.build_tables(
        store,
        payload["season"],
        payload["round"],
        session=session,
        event_name=payload.get("eventName", ""),
        total_laps=payload["totalLaps"],
    )
    if tables.get("laps") is None or tables["laps"].empty:
        note(out_dir, payload, "cars are on track but no timed lap is complete", store)
        # Cars are circulating but nobody has completed a timed lap: every lap row so far is an
        # out lap, with no duration. This returned silently, so the log showed track samples
        # climbing and not one word about the model - indistinguishable from a tick that was
        # never reaching the model at all. Seen at the start of Mexico FP1, where it lasted
        # several minutes while the field ran out laps.
        if verbose:
            print("  [tick] cars on track, no completed lap to score yet", flush=True)
        return None
    frame, report = process_inrace.process_race(
        payload["season"],
        payload["round"],
        laps=tables["laps"],
        results=None,
        quali=None,
        weather=tables["weather"],
        track_status=tables["track_status"],
        event=tables["event"],
        race_control=tables["race_control"],
        live=True,
        entry=entry,
    )
    if frame is None:
        if verbose:
            print(f"  [tick] excluded: {report.get('reason')}", flush=True)
        return None

    frame, numeric, categorical = columns_for(
        frame, {"features": bundle["numeric"], "categorical": bundle["categorical"]}
    )
    del numeric, categorical  # the fitted bundle's columns are the ones that matter
    scored = predict(frame, bundle)
    out = snapshot_payload(scored, payload, report, live_tables.coverage(store), bundle)

    os.makedirs(out_dir, exist_ok=True)
    for name, body in (("snapshot", out), ("history", history_payload(scored, payload, bundle))):
        publish(os.path.join(out_dir, f"{name}.json"), body)
    if verbose:
        leader = out["drivers"][0] if out["drivers"] else {}
        print(
            f"  [tick] lap {out['lap']}/{out['totalLaps']}  "
            f"{leader.get('code', '?')} {(leader.get('winProbability') or 0) * 100:.1f}%  "
            f"{len(out['drivers'])} cars  sum {out['probabilitySum']:.2f}",
            flush=True,
        )
    return out


# ---------- the loop ----------


def open_track(client: OpenF1Client, session_key: int, store: SessionStore, out_dir: str):
    """A LiveTrack for this session, or None when no centre line exists for the circuit.

    The shape comes from a replay artifact already built at the same track rather than being
    fitted live: fitting wants a clean fast lap, which does not exist in the opening minutes of
    a race - exactly when someone is watching. Without a match the track view is unavailable and
    the timing tower carries the session alone, which is better than a guessed shape.
    """
    sessions = client.get("sessions", allow_missing=True, session_key=session_key)
    session = sessions[0] if sessions else {}
    circuit = session.get("circuit_short_name")
    centre = live_track.find_centreline(ARTIFACT_ROOT, circuit)
    if centre is None:
        print(f"[track] no centre line for {circuit!r}; the live page will show timing only", flush=True)
        return None, session

    drivers = [
        {
            "driverNumber": int(row["driver_number"]),
            "code": row.get("name_acronym"),
            "name": row.get("full_name"),
            "team": row.get("team_name"),
            "colour": f"#{row['team_colour']}" if row.get("team_colour") else None,
            "headshot": row.get("headshot_url"),
        }
        for row in sorted(
            {r["driver_number"]: r for r in store.rows("drivers")}.values(),
            key=lambda r: int(r["driver_number"]),
        )
    ]
    if not drivers:
        return None, session
    # Anchor on the first lap, not the session's published start, so a live artifact and
    # a replay artifact of the same race share one clock and can be compared directly.
    # Mexico 2024 differs by 3m35s between the two.
    t0 = live_tables.session_start(store, None)
    track = live_track.LiveTrack(out_dir, centre, drivers, t0)
    track.fetched_to = t0
    print(
        f"[track] centre line from {centre.get('season')} round {centre.get('round')} "
        f"at {circuit} ({centre['trackLengthM']:.0f} m), {len(drivers)} cars",
        flush=True,
    )
    return track, session


def run(
    entry_path: str,
    interval: float,
    replay: bool,
    speed: float,
    max_ticks: int | None,
    db_path: str | None,
    no_track: bool = False,
) -> None:
    entry, payload = entry_list.load(entry_path)
    session_key = int(payload["sessionKey"])
    bundle = load_model()
    db = db_path or os.path.join(DATA_ROOT, "live", f"{session_key}.db")
    store = SessionStore(db, session_key)
    client = OpenF1Client()
    # `verbose` so a failing endpoint says so. Without it `poll()` swallows per-endpoint errors
    # and the only symptom is a store that stops growing - which looks exactly like a session
    # where nothing is happening yet. At Mexico FP3 the store sat still for eight minutes and the
    # log said nothing; it turned out OpenF1 genuinely had no data, but there was no way to tell
    # that from here without querying the source by hand.
    source = (
        ReplayPoller(client, session_key, store, speed=speed)
        if replay
        else RestPoller(client, session_key, store, verbose=True)
    )
    out_dir = os.path.join(ARTIFACT_ROOT, "live", str(session_key))
    mode = f"replay x{speed:g}" if replay else "live"
    print(f"[run] session {session_key}, {mode}, every {interval:g}s -> {out_dir}", flush=True)

    track, session = None, None
    ticks = 0
    try:
        while max_ticks is None or ticks < max_ticks:
            started = time.monotonic()
            source.poll()
            ticks += 1
            # The track is anchored on the first lap too, so there is nothing to open until one
            # exists. Attempting it earlier only produced the same exception once a tick.
            if track is None and not no_track and store.count("laps"):
                try:
                    track, session = open_track(client, session_key, store, out_dir)
                except Exception as exc:  # noqa: BLE001 - timing must survive a track failure
                    print(f"  [track] unavailable: {exc!r}", flush=True)
                    track = None
            if track is not None:
                try:
                    # How far the session has got: the simulated clock in a rehearsal, the wall
                    # clock live. Positions are pulled up to there and no further, so a replay
                    # never reads ahead of its own playhead.
                    upto = getattr(source, "now", None) or datetime.now(timezone.utc)
                    added = 0
                    while track.fetched_to < upto:
                        end = min(upto, track.fetched_to + timedelta(seconds=LOCATION_WINDOW_S))
                        rows = location_window(client, session_key, track.fetched_to, end)
                        track.fetched_to = end
                        added += track.add(rows)
                    if added:
                        track.write_manifest(session_key, payload.get("eventName", ""), payload["totalLaps"])
                        print(f"  [track] +{added} samples, {track.samples} total", flush=True)
                except Exception as exc:  # noqa: BLE001
                    print(f"  [track] batch failed: {exc!r}", flush=True)
            try:
                tick(store, entry, payload, bundle, out_dir, session)
            except Exception as exc:  # noqa: BLE001 - one bad tick must not end the race
                print(f"  [tick] failed: {exc!r}", flush=True)
            if getattr(source, "finished", False):
                print("[run] replay reached the end of the session", flush=True)
                break
            if max_ticks is None or ticks < max_ticks:
                time.sleep(0.0 if replay else max(0.0, interval - (time.monotonic() - started)))
    except KeyboardInterrupt:
        print("\n[run] stopped; the store and the last snapshot are kept", flush=True)
    finally:
        client.close()
        store.close()


def main() -> None:
    parser = argparse.ArgumentParser(description="Collect, process and predict a live race.")
    sub = parser.add_subparsers(dest="command", required=True)

    fit_parser = sub.add_parser("fit", help="train on every race before the one about to run")
    fit_parser.add_argument("--processed", required=True, help="directory holding inrace.parquet")
    fit_parser.add_argument("--before-season", type=int, required=True)
    fit_parser.add_argument("--before-round", type=int, required=True)

    run_parser = sub.add_parser("run", help="follow a session and publish a snapshot each tick")
    run_parser.add_argument("--entry", required=True, help="entry list from entry_list.py")
    run_parser.add_argument("--interval", type=float, default=15.0)
    run_parser.add_argument("--replay", action="store_true", help="rehearse on a finished session")
    run_parser.add_argument("--speed", type=float, default=60.0)
    run_parser.add_argument("--max-ticks", type=int)
    run_parser.add_argument("--db")
    run_parser.add_argument("--no-track", action="store_true", help="timing only; skip car positions")

    args = parser.parse_args()
    if args.command == "fit":
        fit(args.processed, args.before_season, args.before_round)
    else:
        run(args.entry, args.interval, args.replay, args.speed, args.max_ticks, args.db, args.no_track)


if __name__ == "__main__":
    main()
