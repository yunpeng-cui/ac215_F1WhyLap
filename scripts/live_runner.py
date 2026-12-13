"""The live pipeline: collect, process, predict, publish - once a lap, on a laptop.

    fit  -> {ARTIFACT_ROOT}/inrace-live/{model.joblib, manifest.json}
    run  -> {ARTIFACT_ROOT}/live/{session_key}/snapshot.json   (until stopped by hand)
    auto -> the same, unattended: builds its own entry list, stops after the flag (race-day timer)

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
import errno
import json
import os
import shutil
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
import gcp_rest  # noqa: E402
import live_auto  # noqa: E402
import live_planner  # noqa: E402
import live_tables  # noqa: E402
import live_track  # noqa: E402
import pipeline_log  # noqa: E402
import process_inrace  # noqa: E402
from live_session import ReplayPoller, RestPoller, SessionStore, location_window  # noqa: E402
from openf1_client import OpenF1Client, OpenF1Error  # noqa: E402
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
# A cloud runner writes here through a GCS volume mount. This must not replace ARTIFACT_ROOT,
# which also holds the fitted model bundle and replay centre-lines inside the image.
LIVE_ROOT = os.getenv("WHYLAP_LIVE_ROOT", os.path.join(ARTIFACT_ROOT, "live"))
# Frozen circuit geometry may live on the shared volume even when the fitted bundle remains in
# the image. Keeping this independent lets a small cloud-runner image reuse historical centre
# lines without copying every replay binary into it.
CENTRELINE_ROOT = os.getenv("WHYLAP_CENTRELINE_ROOT", ARTIFACT_ROOT)
# GCS Fuse does not support a long-lived append handle while another container reads/replaces the
# same object. In cloud runs the growing binary is therefore built on the container filesystem
# and published to LIVE_ROOT as a complete object after each batch.
TRACK_STAGE_ROOT = os.getenv("WHYLAP_TRACK_STAGE_ROOT")
# Per-race inputs (`<session-key>_entry.json`, an optional `<session-key>_grid.txt`). On Cloud Run
# this is `gs://ac215-f1whylap-data/config/`, beside LIVE_ROOT on the same bucket volume, which is
# where deploy/LIVE_CLOUD.md has always told people to put a hand-built entry list. On a laptop it
# is `data/live/`, where docs/guides/LIVE_RUNBOOK.md writes one.
_DEFAULT_CONFIG_ROOT = (
    os.path.join(os.path.dirname(LIVE_ROOT), "config")
    if os.getenv("WHYLAP_LIVE_ROOT")
    else os.path.join(DATA_ROOT, "live")
)
CONFIG_ROOT = os.getenv("WHYLAP_CONFIG_ROOT", _DEFAULT_CONFIG_ROOT)
# How often `auto` asks again for an entry list OpenF1 cannot build yet (no driver list before the
# session window opens), and for how long after the scheduled start it keeps trying.
ENTRY_RETRY_S = 60
ENTRY_GIVE_UP_AFTER_START = timedelta(minutes=30)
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
            "" if win_by else bundle.get("degradedReason") or "the three-model bundle scored nothing this tick"
        ),
        "explainedDriver": favourite,
        "explainedLap": settled[-1] if settled else 0,
        "explanations": explanations(frame, bundle, favourite, payload, settled[-1] if settled else 0),
        # Labels never exist live; saying so keeps anything downstream from looking for them.
        "hasOutcome": False,
    }


def tick_log(payload: dict, out: dict | None, started: float, reason: str = "") -> None:
    """One `live_tick` JSON line per tick, beside the human line.

    Every other step of this pipeline logs through `pipeline_log` - that is what Cloud Logging
    parses into fields and what `docs/guides/monitoring.md` covers - and the live runner was the one
    that did not. It printed `[tick] lap 71/71 SAI 81.1%` and nothing else, so the session this
    whole project exists to serve was the only one that could not be grepped, counted or charted
    afterwards. A race lasts two hours and happens once; there is no re-running it to get the
    numbers back.

    A skipped tick is logged too, with its reason. Those are not failures - waiting for the first
    timed lap is the normal start of every session - but "nothing scored for eleven minutes" is
    only visible if the quiet ticks say so themselves.
    """
    duration_ms = round((time.monotonic() - started) * 1000, 1)
    common = {
        "session_key": payload.get("sessionKey"),
        "event_name": payload.get("eventName", ""),
        "duration_ms": duration_ms,
    }
    if out is None:
        pipeline_log.log_event(
            "live_tick", f"[tick] nothing scored: {reason}", scored=False, reason=reason, **common
        )  # fmt: skip
        return
    drivers = out.get("drivers") or []
    # Per model, the car it rates highest and by how much. The models disagree about the level far
    # more than the order, and a log that records only the highlighted one cannot show that later.
    top = {}
    for model_id in out.get("models") or []:
        rated = [(d.get("winProbabilityBy", {}).get(model_id), d.get("code")) for d in drivers]
        best = max(((p, c) for p, c in rated if p is not None), default=None)
        if best is not None:
            top[model_id] = {"driver": best[1], "win": round(float(best[0]), 5)}
    pipeline_log.log_event(
        "live_tick",
        f"[tick] lap {out.get('lap')}/{out.get('totalLaps')} scored for {len(drivers)} cars",
        scored=True, lap=out.get("lap"), total_laps=out.get("totalLaps"), cars=len(drivers),
        laps_spanned=out.get("lapsSpanned"), probability_sum=out.get("probabilitySum"),
        models=out.get("models"), primary_model=out.get("primaryModel"), top_by_model=top,
        # A degraded tick still publishes and still looks healthy on the page; the reason it is
        # serving one model instead of three only exists here.
        degraded=out.get("degraded"), degraded_reason=out.get("degradedReason", ""),
        explained_driver=out.get("explainedDriver"), **common,
    )  # fmt: skip


# ---------- the qualifying classification ----------


def _last_present(values) -> tuple[float | None, int | None]:
    """The last non-null entry of a per-segment list, and which segment it came from (1-based).

    OpenF1 gives qualifying times and gaps as `[Q1, Q2, Q3]`, padded with nulls for the segments a
    driver never reached. The last one present is their final say - but *which* segment it is
    matters and is returned with it: a Q1 gap is measured against the Q1 leader, so printing it
    in the same column as a Q3 gap, unlabelled, invents a comparison that was never made.
    """
    if isinstance(values, (int, float)):
        return float(values), None
    present = [(i, v) for i, v in enumerate(values or [], start=1) if v is not None]
    if not present:
        return None, None
    index, value = present[-1]
    return float(value), index


def qualifying_rows(client: OpenF1Client, quali_key: int) -> list[dict]:
    """One row per car in a finished qualifying session, in classified order."""
    results = client.get("session_result", session_key=quali_key)
    drivers = {int(d["driver_number"]): d for d in client.get("drivers", session_key=quali_key)}
    rows = []
    for row in results:
        number = int(row["driver_number"])
        driver = drivers.get(number, {})
        best, best_segment = _last_present(row.get("duration"))
        gap, gap_segment = _last_present(row.get("gap_to_leader"))
        rows.append(
            {
                "position": row.get("position"),
                "driverNumber": number,
                "code": driver.get("name_acronym"),
                "name": driver.get("full_name"),
                "team": driver.get("team_name"),
                "colour": f"#{driver['team_colour']}" if driver.get("team_colour") else None,
                "laps": row.get("number_of_laps"),
                "best": best,
                "bestSegment": best_segment,
                "gapToLeader": gap,
                "gapSegment": gap_segment,
                "dnf": bool(row.get("dnf")),
                "dns": bool(row.get("dns")),
                "dsq": bool(row.get("dsq")),
            }
        )
    # A car with no position is not an ordering of zero - it is unclassified, and sorting it to
    # the front would put it on pole. Mexico 2026 has one: car 30 (LAW) comes back with
    # `position: null` and `number_of_laps: 0` while still carrying Q2 and Q3 times of 77.207 and
    # 77.029 - quick enough for the top half of the grid. Whatever that means, this endpoint does
    # not say, so the row is carried through as it is and the page reports it as unclassified
    # rather than guessing at a reason. Unclassified cars sort last, in car-number order.
    return sorted(rows, key=lambda r: (r["position"] is None, r["position"] or 0, r["driverNumber"]))


def qualifying_session(client: OpenF1Client, race: dict) -> dict | None:
    """The qualifying session of a race's meeting, or None. The latest one, so a re-run qualifying
    supersedes the abandoned attempt rather than tying."""
    siblings = client.get("sessions", allow_missing=True, meeting_key=race.get("meeting_key"))
    quali = [s for s in siblings if str(s.get("session_name", "")).strip().lower() == "qualifying"]
    return sorted(quali, key=lambda s: str(s.get("date_start") or ""))[-1] if quali else None


def publish_qualifying(client: OpenF1Client, race_session_key: int, out_dir: str) -> dict | None:
    """Write the meeting's qualifying classification beside the race's live artifacts.

    Fetched here, on the laptop, and served from disk by the API - the same split as every other
    live artifact (ADR-004). It matters more than usual for this one: OpenF1 restricts all access
    from thirty minutes before a session until it ends, which is exactly the window the race page
    is open. A grid fetched at display time would be unavailable for the whole race.

    The result is the *qualifying classification*, not the starting grid. Penalties, pit-lane
    starts and stewards' decisions are applied afterwards and are not in this endpoint, so the
    page must not call it a grid. See the `isStartingGrid: False` in the payload.
    """
    sessions = client.get("sessions", allow_missing=True, session_key=race_session_key)
    if not sessions:
        print(f"[quali] no session {race_session_key} in OpenF1; skipping the classification", flush=True)
        return None
    race = sessions[0]
    session = qualifying_session(client, race)
    if session is None:
        print(f"[quali] meeting {race.get('meeting_key')} has no qualifying session; skipping", flush=True)
        return None
    rows = qualifying_rows(client, int(session["session_key"]))
    body = {
        "raceSessionKey": race_session_key,
        "qualifyingSessionKey": int(session["session_key"]),
        "eventName": race.get("meeting_name") or race.get("circuit_short_name") or "",
        "circuit": race.get("circuit_short_name"),
        "country": race.get("country_name"),
        "sessionEndedAt": session.get("date_end"),
        "fetchedAt": datetime.now(timezone.utc).isoformat(),
        # Read by the page, which must not label this a grid. Stated in the payload rather than
        # left to the frontend to remember, so there is one place the claim is made.
        "isStartingGrid": False,
        "rows": rows,
    }
    os.makedirs(out_dir, exist_ok=True)
    publish(os.path.join(out_dir, "qualifying.json"), body)
    classified = [r for r in rows if r["position"] is not None]
    print(
        f"[quali] {len(rows)} cars from session {session['session_key']}, {len(classified)} classified -> {out_dir}",
        flush=True,
    )
    pipeline_log.log_event(
        "qualifying_published", f"[quali] {len(rows)} cars for session {race_session_key}",
        session_key=race_session_key, qualifying_session_key=int(session["session_key"]),
        cars=len(rows), classified=len(classified),
        order=[r["code"] for r in classified],
    )  # fmt: skip
    return body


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


def publish_file(source: str, path: str) -> None:
    """Atomically publish a completed binary/file from local staging to shared storage."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    tmp = f"{path}.tmp-{os.getpid()}"
    for attempt in range(PUBLISH_ATTEMPTS):
        try:
            shutil.copyfile(source, tmp)
            os.replace(tmp, path)
            return
        except OSError as exc:
            if attempt == PUBLISH_ATTEMPTS - 1 or exc.errno not in {
                errno.EACCES,
                errno.EBUSY,
                errno.ESTALE,
            }:
                raise
            time.sleep(0.2)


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
                        name: [round(float(v), 5) for v in values.loc[group.index]] for name, values in win_by.items()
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
    started = time.monotonic()
    # OpenF1 may create placeholder lap rows shortly before lights out. They count as rows but
    # carry no `date_start`, so they cannot anchor the session clock yet. Treat that exactly like
    # an empty lap table: it is a healthy collector waiting for the start, not a failed tick.
    lap_rows = store.rows("laps")
    if not lap_rows or not any(row.get("date_start") for row in lap_rows):
        note(out_dir, payload, "no lap has been recorded yet", store)
        tick_log(payload, None, started, "no lap has been recorded yet")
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
        tick_log(payload, None, started, "cars are on track but no timed lap is complete")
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
        tick_log(payload, None, started, f"excluded by the processor: {report.get('reason')}")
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
    # After the publish, so `duration_ms` is the whole tick: polling, scoring and writing. That is
    # the number worth watching against the interval, since a tick slower than the interval means
    # the runner is falling behind the race rather than keeping up with it.
    tick_log(payload, out, started)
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
    centre = live_track.find_centreline(CENTRELINE_ROOT, circuit)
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
    track_dir = os.path.join(TRACK_STAGE_ROOT, str(session_key)) if TRACK_STAGE_ROOT else out_dir
    track = live_track.LiveTrack(track_dir, centre, drivers, t0)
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
    stop_rule: "live_auto.StopRule | None" = None,
    on_tick=None,
) -> None:
    """Follow one session until it is stopped.

    `stop_rule` and `on_tick` are only passed by `auto`. Without them - `live_runner.py run`, on a
    laptop or in a rehearsal - a live run keeps polling until someone stops it, as it always has.
    """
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
    out_dir = os.path.join(LIVE_ROOT, str(session_key))
    mode = f"replay x{speed:g}" if replay else "live"
    print(f"[run] session {session_key}, {mode}, every {interval:g}s -> {out_dir}", flush=True)
    pipeline_log.log_event(
        "live_start", f"[run] following session {session_key} ({mode})", session_key=session_key,
        event_name=payload.get("eventName", ""), mode=mode, interval_s=interval,
        total_laps=payload.get("totalLaps"), out_dir=out_dir,
        # Which models this run can actually serve, said at the start rather than inferred later
        # from the ticks. A bundle that failed to load is the difference between three curves and
        # one, and it is decided here, once, before the session begins.
        models=bundle["modelIds"], degraded_reason=bundle.get("degradedReason", ""),
    )  # fmt: skip

    # Fetched once here rather than left to a separate command someone has to remember on the
    # morning of a race. Skipped when the file already exists, so a restart mid-session does not
    # spend a request on something that cannot change - qualifying is over before the race starts.
    if not replay and not os.path.exists(os.path.join(out_dir, "qualifying.json")):
        try:
            publish_qualifying(client, session_key, out_dir)
        except Exception as exc:  # noqa: BLE001 - a missing grid must not stop a race being recorded
            print(f"[quali] could not publish the classification: {exc!r}", flush=True)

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
                        if track.out_dir != out_dir:
                            # Data first, manifest second: readers may briefly see extra bytes,
                            # but never a sample count pointing past the available binary.
                            publish_file(track.blob_path, os.path.join(out_dir, "progress.bin"))
                            publish_file(
                                os.path.join(track.out_dir, "manifest.json"),
                                os.path.join(out_dir, "manifest.json"),
                            )
                        print(f"  [track] +{added} samples, {track.samples} total", flush=True)
                except Exception as exc:  # noqa: BLE001
                    print(f"  [track] batch failed: {exc!r}", flush=True)
            try:
                tick(store, entry, payload, bundle, out_dir, session)
            except Exception as exc:  # noqa: BLE001 - one bad tick must not end the race
                # ERROR severity, so a failing tick is one `severity=ERROR` filter away rather
                # than something to be found by eye in two hours of scrollback.
                pipeline_log.log_event(
                    "live_tick_failed", f"[tick] failed: {exc!r}"[:500], severity="ERROR",
                    session_key=session_key, event_name=payload.get("eventName", ""),
                    tick=ticks, error=repr(exc)[:300],
                )  # fmt: skip
                print(f"  [tick] failed: {exc!r}", flush=True)
            if getattr(source, "finished", False):
                print("[run] replay reached the end of the session", flush=True)
                break
            # The simulated clock in a rehearsal, the wall clock live - the same choice the track
            # makes above, so a replayed race ends on its own flag too.
            now = getattr(source, "now", None) or datetime.now(timezone.utc)
            if on_tick is not None:
                try:
                    on_tick(now)
                except Exception as exc:  # noqa: BLE001 - a missed heartbeat must not end the race
                    print(f"  [lock] heartbeat failed: {exc!r}", flush=True)
            if stop_rule is not None:
                # Read from the store the collector already fills every tick: no extra request.
                reason = stop_rule.reason(now, store.rows("race_control"))
                if reason:
                    print(f"[run] stopping by itself: {reason}", flush=True)
                    break
            if max_ticks is None or ticks < max_ticks:
                time.sleep(0.0 if replay else max(0.0, interval - (time.monotonic() - started)))
    except KeyboardInterrupt:
        print("\n[run] stopped; the store and the last snapshot are kept", flush=True)
    finally:
        # In `finally`, so the line exists however the run ended - stopped by hand, out of ticks,
        # or carried out by an exception. A run that logged a start and never a stop is the one
        # case worth noticing afterwards, and that only reads as missing if the stop is reliable.
        pipeline_log.log_event(
            "live_stop", f"[run] stopped after {ticks} ticks", session_key=session_key,
            event_name=payload.get("eventName", ""), ticks=ticks,
            rows={name: store.count(name) for name in ("laps", "position", "drivers", "weather")},
        )  # fmt: skip
        client.close()
        store.close()


# ---------- race day with nobody at the keyboard ----------


def race_session(client: OpenF1Client, session_key: int) -> dict:
    rows = client.get("sessions", allow_missing=True, session_key=session_key)
    if not rows:
        raise SystemExit(f"[auto] OpenF1 has no session {session_key}")
    return rows[0]


def event_name(client: OpenF1Client, session: dict) -> str:
    try:
        meetings = client.get("meetings", allow_missing=True, meeting_key=session.get("meeting_key"))
    except Exception:  # noqa: BLE001 - a name is cosmetic
        meetings = []
    if meetings and meetings[0].get("meeting_name"):
        return str(meetings[0]["meeting_name"])
    return str(session.get("circuit_short_name") or "")


def official_round(season: int, date_start: str) -> int:
    """FastF1/Ergast's round number, which the processed table and the fit use - not OpenF1's."""
    from collect_openf1 import ergast_rounds, round_for_start  # noqa: PLC0415 - pulls in fastf1

    rnd = round_for_start(ergast_rounds(season), str(date_start)[:10])
    if rnd is None:
        raise SystemExit(f"[auto] no official round on {str(date_start)[:10]} in the {season} calendar")
    return rnd


def ensure_entry(client: OpenF1Client, session: dict, config_root: str = CONFIG_ROOT, sleep=time.sleep) -> str:
    """The race's entry list: a hand-built one if someone put it there, otherwise built here.

    Built the way docs/guides/LIVE_RUNBOOK.md builds it by hand, from the same `entry_list.build`:
    round from the official calendar, lap count from deploy/race_laps.json, grid from the
    qualifying classification - or from `<session-key>_grid.txt` (`VER=1,NOR=2,...`) when a person
    has written one, because qualifying order is not the grid once penalties are applied.

    OpenF1 has no driver list for a race until its session window opens, so this asks again every
    minute and gives up 30 minutes after the scheduled start.
    """
    key = int(session["session_key"])
    path = os.path.join(config_root, f"{key}_entry.json")
    if os.path.exists(path):
        print(f"[auto] using the entry list already at {path}", flush=True)
        return path

    laps = live_auto.total_laps(session.get("circuit_short_name", ""), live_planner.load_race_laps())
    season = int(session.get("year") or str(session["date_start"])[:4])
    rnd = official_round(season, session["date_start"])
    name = event_name(client, session)
    override = os.path.join(config_root, f"{key}_grid.txt")
    start = live_auto.parse_utc(session.get("date_start")) or live_auto.utc_now()
    give_up = start + ENTRY_GIVE_UP_AFTER_START

    while True:
        try:
            if os.path.exists(override):
                with open(override, encoding="utf-8") as handle:
                    grid, source = entry_list.parse_grid(handle.read()), override
            else:
                quali = qualifying_session(client, session)
                if quali is None:
                    raise OpenF1Error("the meeting has no qualifying session yet")
                grid = live_auto.grid_from_classification(qualifying_rows(client, int(quali["session_key"])))
                source = f"qualifying session {quali['session_key']}"
            if not grid:
                raise OpenF1Error("the qualifying classification is empty")
            payload = entry_list.build(client, key, season, rnd, laps, grid, name)
            break
        except OpenF1Error as exc:
            if live_auto.utc_now() >= give_up:
                raise SystemExit(f"[auto] could not build the entry list by {give_up:%H:%M} UTC: {exc}") from exc
            print(f"[auto] entry list not ready ({exc}); asking again in {ENTRY_RETRY_S}s", flush=True)
            sleep(ENTRY_RETRY_S)

    os.makedirs(config_root, exist_ok=True)
    publish(path, payload)
    cars = len(payload["entries"])
    print(f"[auto] entry list: {cars} cars, {laps} laps, round {rnd}, grid from {source}", flush=True)
    for label, codes in payload["warnings"].items():
        if codes:
            print(f"  WARNING {label}: {', '.join(str(c) for c in codes)}", flush=True)
    pipeline_log.log_event(
        "live_entry_built", f"[auto] entry list for session {key}", session_key=key, round=rnd,
        total_laps=laps, cars=len(payload["entries"]), grid_source=source, warnings=payload["warnings"],
    )  # fmt: skip
    return path


def auto(session_key: int, interval: float = 15.0, db_path: str | None = None, no_track: bool = False) -> None:
    """Follow one Race from start to finish with nobody at the keyboard. What a race-day timer runs.

    1. Re-read the session. If it now starts more than an hour away it was moved: set new timers
       for the new time, take down the cluster brought up for the old one, and exit.
    2. Take the one-runner-per-session lock, or exit if another runner holds it.
    3. Build the entry list (or use the one a person left in the config folder).
    4. `run` as usual, but stop by itself after the chequered flag plus 10 minutes, or 4 hours
       after the scheduled start, whichever is first.
    5. On the way out, however it ended: release the lock and take the Kubernetes cluster down.

    Google Cloud is only touched when `WHYLAP_GCP_PROJECT` is set (`gcp_rest.Settings`). On a
    laptop this is `run` plus the entry list, the file lock and the stop rule.
    """
    settings = gcp_rest.Settings.from_env()
    gcp = gcp_rest.Gcp(settings) if settings.enabled else None

    def cluster_down(why: str) -> None:
        if gcp is None or not settings.k8s_trigger:
            return
        try:
            gcp.run_k8s("down")
            print(f"[auto] asked Cloud Build to take the cluster down ({why})", flush=True)
        except Exception as exc:  # noqa: BLE001 - the backstop timer will do it
            print(f"[auto] could not start k8s-down ({exc!r}); the backstop timer will", flush=True)

    with OpenF1Client() as client:
        session = race_session(client, session_key)
        now = live_auto.utc_now()
        if live_auto.start_check(session, now) == "early":
            print(f"[auto] session {session_key} now starts at {session.get('date_start')}; re-arming", flush=True)
            if gcp is not None:
                old_stamp = os.getenv("WHYLAP_SCHEDULED_START", "")
                new_stamp = live_planner.parse_utc(session["date_start"]).strftime("%Y%m%d%H%M")
                if old_stamp and old_stamp != new_stamp:
                    for name in live_planner.cancel_cluster_timers(gcp, session_key, old_stamp):
                        print(f"  [cancelled] {name}", flush=True)
                for timer, outcome in live_planner.schedule_race(gcp, session, now):
                    print(f"  [{outcome}] {timer.name} at {live_planner.rfc3339(timer.fire_at)}", flush=True)
            cluster_down("the race was moved later")
            return

        lock = live_auto.RunnerLock(session_key, gcp, local_dir=LIVE_ROOT)
        if not lock.acquire(now):
            # Not our cluster to take down: the runner holding the lock will do that.
            print(f"[auto] another runner is already following session {session_key}; exiting", flush=True)
            return
        try:
            entry_path = ensure_entry(client, session)
        except BaseException:
            lock.release()
            cluster_down("the entry list could not be built")
            raise

    start = live_auto.parse_utc(session.get("date_start")) or live_auto.utc_now()
    try:
        run(
            entry_path, interval, False, 60.0, None, db_path, no_track,
            stop_rule=live_auto.StopRule(deadline=start + live_auto.HARD_CAP),
            on_tick=lock.heartbeat,
        )  # fmt: skip
    finally:
        lock.release()
        cluster_down("the runner stopped")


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

    quali_parser = sub.add_parser(
        "qualifying", help="publish the meeting's qualifying classification for a race session"
    )
    quali_parser.add_argument("--session", type=int, required=True, help="the RACE session key")

    auto_parser = sub.add_parser(
        "auto", help="race day, unattended: build the entry list, follow the Race, stop after the flag"
    )
    auto_parser.add_argument(
        "--session-key", type=int, default=os.getenv("WHYLAP_SESSION_KEY"),
        help="the RACE session key (default: $WHYLAP_SESSION_KEY, which the race-day timer sets)",
    )  # fmt: skip
    auto_parser.add_argument("--interval", type=float, default=15.0)
    auto_parser.add_argument("--db")
    auto_parser.add_argument("--no-track", action="store_true", help="timing only; skip car positions")

    args = parser.parse_args()
    if args.command == "auto":
        if not args.session_key:
            parser.error("auto needs --session-key or WHYLAP_SESSION_KEY")
        auto(int(args.session_key), args.interval, args.db, args.no_track)
    elif args.command == "fit":
        fit(args.processed, args.before_season, args.before_round)
    elif args.command == "qualifying":
        client = OpenF1Client()
        try:
            publish_qualifying(client, args.session, os.path.join(LIVE_ROOT, str(args.session)))
        finally:
            client.close()
    else:
        run(args.entry, args.interval, args.replay, args.speed, args.max_ticks, args.db, args.no_track)


if __name__ == "__main__":
    main()
