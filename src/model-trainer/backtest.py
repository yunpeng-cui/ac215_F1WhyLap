"""Expanding-window backtest for the in-race model.

For every race in an evaluation period, the model is trained on *every race before it* and nothing
else, which is what a deployed model would have known at that moment. This replaces the single
chronological split, where the model judged on race 170 had been trained on data ending at race
124 and was 46 races stale.

Split, by season boundary:

    training pool   2018-2023   seeds the first window, then grows
    validation      2024        choose features and hyperparameters here
    test            2025-2026   hyperparameters frozen; the only honest number

2026 is reported on its own because it is a different regulation era (new power units, active
aero, no DRS) and the feature distribution has measurably moved.

    uv run --project src/model-trainer python backtest.py --data <root>/processed/v0.4 \
        --period validation --model logreg

Nothing here chooses a model. It takes a factory, so logistic regression, LightGBM and an EBM
are all measured by the same protocol.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from pathlib import Path

import features as feature_sets
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import brier_score_loss, log_loss
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

RACE_KEY = ["Season", "Round"]
SNAPSHOT = ["Season", "Round", "LapNumber"]
TARGETS = {"won": 1, "podium": 3}  # label -> how many drivers carry it in each race
STAGES = {"0-25%": 0.25, "25-50%": 0.5, "50-75%": 0.75, "75-100%": 1.0}

TRAIN_POOL_THROUGH = 2023
VALIDATION_SEASONS = (2024,)
TEST_SEASONS = (2025, 2026)


@dataclass
class Config:
    model: str = "logreg"
    retrain_every: int = 1  # retrain before every Nth race; 1 is the realistic case
    weighting: str = "uniform"  # uniform | exponential | era
    half_life_races: float = 60.0  # for exponential weighting
    era_from_season: int = 2022  # for era weighting: ground-effect regulations onwards
    normalise_per_lap: bool = True  # scale each lap's probabilities to sum to 1 / 3
    features: tuple[str, ...] = ()  # extra sets from features.py, e.g. ("F1", "F2")
    use_extra: bool = False  # also feed the processed-but-not-contracted columns (meta["extra"])
    seed: int = 0
    params: dict = field(default_factory=dict)


# ---------- splits ----------


def race_index(df: pd.DataFrame) -> pd.DataFrame:
    """One row per race in chronological order, with the position used to order training."""
    races = df[RACE_KEY].drop_duplicates().sort_values(RACE_KEY).reset_index(drop=True)
    races["order"] = range(len(races))
    return races


def period_races(races: pd.DataFrame, period: str) -> pd.DataFrame:
    if period == "validation":
        return races[races.Season.isin(VALIDATION_SEASONS)]
    if period == "test":
        return races[races.Season.isin(TEST_SEASONS)]
    if period == "pool":
        # The training pool walked as if it were being predicted, which yields an out-of-fold
        # prediction for each of its races. A correction layer has to be fitted on predictions
        # the base model did not train on; fitted on in-sample ones it learns to repair
        # memorised fit and behaves differently in deployment. Not an evaluation period: these
        # races are also training data for the periods above, so their scores prove nothing.
        return races[races.Season <= TRAIN_POOL_THROUGH]
    raise ValueError(f"period must be 'validation', 'test' or 'pool', not {period!r}")


# ---------- model factories ----------


def logreg_factory(numeric: list[str], categorical: list[str], config: Config):
    """The current production model, as the baseline every alternative must beat."""
    prepare = ColumnTransformer(
        [
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )
    params = {"max_iter": 2000, "random_state": config.seed, **config.params}
    return make_pipeline(prepare, LogisticRegression(**params))


class ConditionalLogitPipeline:
    """Preprocessing plus a conditional logit, carrying the lap grouping through both ends.

    sklearn's Pipeline cannot forward an extra `groups` argument to predict, and this model needs
    it at both ends: the softmax denominator is the set of drivers running in that lap.
    It also produces both targets from a single fit, because the podium figure is sampled from
    the same Plackett-Luce scores as the win figure instead of coming from a second model that
    could contradict it.
    """

    needs_groups = True
    provides_all_targets = True

    def __init__(self, prepare, model):
        self.prepare, self.model = prepare, model

    def fit(self, X, y, groups=None, sample_weight=None):
        matrix = self.prepare.fit_transform(X)
        matrix = matrix.toarray() if hasattr(matrix, "toarray") else matrix
        self.model.fit(matrix, y, groups=groups, sample_weight=sample_weight)
        return self

    def _matrix(self, X):
        matrix = self.prepare.transform(X)
        return matrix.toarray() if hasattr(matrix, "toarray") else matrix

    def predict_proba(self, X, groups=None):
        return self.model.predict_proba(self._matrix(X), groups=groups)

    def predict_target(self, X, target: str, groups=None):
        matrix = self._matrix(X)
        if target == "won":
            return self.model.predict_proba(matrix, groups=groups)[:, 1]
        return self.model.predict_podium_proba(matrix, groups=groups)[:, 1]


def conditional_logit_factory(numeric: list[str], categorical: list[str], config: Config):
    """One softmax over the drivers in a lap, rather than N independent binary models."""
    from conditional_logit import ConditionalLogit

    prepare = ColumnTransformer(
        [
            ("num", make_pipeline(SimpleImputer(strategy="median"), StandardScaler()), numeric),
            ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
        ]
    )
    params = {"l2": 1.0, "random_state": config.seed, **config.params}
    return ConditionalLogitPipeline(prepare, ConditionalLogit(**params))


def lightgbm_factory(numeric: list[str], categorical: list[str], config: Config):
    """Gradient boosting that learns the interactions a linear model cannot represent.

    Categorical columns are passed through natively rather than one-hot encoded: driver_id alone
    has 44 levels, and LightGBM partitions a categorical feature directly instead of being handed
    44 sparse indicator columns to split one at a time.
    """
    from gbm import LightGBMModel

    params = dict(config.params)
    monotone = bool(params.pop("monotone", True))
    return LightGBMModel(numeric, categorical, params=params, monotone=monotone, seed=config.seed)


def ebm_factory(numeric: list[str], categorical: list[str], config: Config):
    """An additive model whose shape functions are the explanation, not a post-hoc attribution."""
    from ebm import EBMModel

    return EBMModel(numeric, categorical, params=dict(config.params), seed=config.seed)


def lambdarank_factory(numeric: list[str], categorical: list[str], config: Config):
    """A listwise ranker, whose scores are mapped to probabilities by a swept temperature."""
    from ranker import LambdaRankModel

    return LambdaRankModel(numeric, categorical, params=dict(config.params), seed=config.seed)


FACTORIES: dict[str, Callable] = {
    "logreg": logreg_factory,
    "condlogit": conditional_logit_factory,
    "lightgbm": lightgbm_factory,
    "ebm": ebm_factory,
    "lambdarank": lambdarank_factory,
}


# ---------- sample weights ----------


def sample_weights(train_order: pd.Series, newest: int, config: Config, seasons: pd.Series) -> np.ndarray | None:
    """How much each training row counts.

    With a rule change in the evaluation period, whether a 2018 race should weigh as much as a
    2025 one is an open question, and an expanding window is the only protocol that can answer it.
    """
    if config.weighting == "uniform":
        return None
    if config.weighting == "exponential":
        age = newest - train_order.to_numpy()
        return np.power(0.5, age / max(config.half_life_races, 1e-9))
    if config.weighting == "era":
        return np.where(seasons.to_numpy() >= config.era_from_season, 1.0, 0.0)
    raise ValueError(f"unknown weighting {config.weighting!r}")


# ---------- the backtest ----------


def normalise(frame: pd.DataFrame, probability: pd.Series, total: int) -> pd.Series:
    """Within one lap the probabilities add up to 1 (win) or 3 (podium); no driver above 100%."""
    lap_sum = probability.groupby([frame[c] for c in SNAPSHOT]).transform("sum")
    return (probability / lap_sum.replace(0, np.nan) * total).clip(upper=1.0).fillna(probability)


def feature_cache_key(data_version: str | None, config: Config) -> str:
    """Identifies a built feature table. The feature definitions are part of the key, so a run
    can never pick up a table built before a definition changed."""
    parts = [
        str(data_version),
        "+".join(config.features) or "F0",
        f"extra={int(config.use_extra)}",
        f"fv={feature_sets.FEATURES_VERSION}",
        f"f4={feature_sets.F4_VARIANT}",
    ]
    return "-".join(parts).replace("/", "_")


def prepare_features(
    df: pd.DataFrame, meta: dict, config: Config, verbose: bool = True, cache: Path | None = None
) -> tuple[pd.DataFrame, list[str], list[str]]:
    """Build the derived columns once and report which ones the model should read.

    Split out from `run` so a hyperparameter sweep can build a feature set once and reuse it:
    F2 alone takes about 460s over the full table, which would otherwise be paid again for every
    value of a hyperparameter that has nothing to do with it.

    Building over the whole table is safe because each derived feature is defined to use only
    earlier laps or earlier races; features.py has a test per family that plants a future value
    and checks it cannot reach the past.
    """
    key = feature_cache_key(meta.get("version"), config) if cache is not None else None
    if key is not None:
        # Checked before anything is built. Placed after the build it still returned the right
        # table, having paid the full ten minutes first and then discarded what it had made.
        # Entries are written after the lap-major sort, so a cached table already satisfies the
        # ordering contract; the key carries the feature version, so a definition change
        # invalidates it rather than quietly serving a table built under the old rules.
        table, names = cache / f"{key}.parquet", cache / f"{key}.json"
        if table.exists() and names.exists():
            kept = json.loads(names.read_text(encoding="utf-8"))
            if verbose:
                print(f"  features read from cache: {table.name}", flush=True)
            return pd.read_parquet(table), kept["numeric"], kept["categorical"]

    categorical = list(meta["categorical"])
    numeric = [c for c in meta["features"] if c not in categorical]
    df = df.copy()

    if config.features:
        df, extra_numeric, extra_categorical = feature_sets.build(df, list(config.features))
        numeric += [c for c in extra_numeric if c not in numeric]
        categorical += [c for c in extra_categorical if c not in categorical]
        if verbose:
            print(
                f"  + {len(extra_numeric) + len(extra_categorical)} derived features from {', '.join(config.features)}",
                flush=True,
            )

    # Columns the processor produces but deliberately keeps out of the model contract:
    # sector and speed-trap pace, the full weather set, qualifying detail.
    if config.use_extra:
        available = [c for c in meta.get("extra", []) if c in df.columns]
        numeric += [c for c in available if c not in numeric]
        if verbose:
            print(f"  + {len(available)} processed columns from meta['extra']", flush=True)

    # Fail here with a readable message rather than deep inside the first imputer fit.
    missing = [c for c in numeric + categorical if c not in df.columns]
    if missing:
        raise ValueError(f"these features are not in the table: {missing}")
    not_numeric = {c: str(df[c].dtype) for c in numeric if not pd.api.types.is_numeric_dtype(df[c])}
    if not_numeric:
        raise ValueError(
            f"numeric features that are not numeric: {not_numeric}. A flag stored as Python "
            f"bools in an object column becomes the strings 'True'/'False' when versions are "
            f"merged; fix it in the processor, not here."
        )

    df[categorical] = df[categorical].astype(str)
    # Every model that scores drivers against each other within a lap needs that lap's rows
    # adjacent: a conditional logit and a ranker both find their groups by looking for runs of
    # equal values, not by grouping. Some feature builders sort driver-major to compute a
    # per-driver difference, which scatters each lap across the frame; leaving it that way
    # turns nearly every group into a single row, those rows are dropped as carrying no
    # comparison, and the model trains on almost nothing while reporting no error at all.
    # Restoring the order here fixes it once for everything downstream.
    df = df.sort_values(SNAPSHOT, kind="stable").reset_index(drop=True)

    if key is not None:
        cache.mkdir(parents=True, exist_ok=True)
        df.to_parquet(cache / f"{key}.parquet", index=False)
        (cache / f"{key}.json").write_text(
            json.dumps({"numeric": numeric, "categorical": categorical}), encoding="utf-8"
        )
    return df, numeric, categorical


def run(
    df: pd.DataFrame,
    meta: dict,
    config: Config,
    period: str,
    verbose: bool = True,
    prepared: tuple[pd.DataFrame, list[str], list[str]] | None = None,
    on_race: Callable[[dict], None] | None = None,
) -> pd.DataFrame:
    """Predictions for every race of `period`, each from a model that saw only earlier races.

    `prepared` accepts the output of `prepare_features` so a sweep does not rebuild them.

    `on_race` is called after each race with the running totals, so a caller can stream progress.
    A backtest over 24 races is otherwise minutes of silence, and the interesting part - whether
    the model is beating the baseline, and where - is visible long before the run ends.
    """
    df, numeric, categorical = prepared if prepared is not None else prepare_features(df, meta, config, verbose)

    races = race_index(df)
    df = df.merge(races, on=RACE_KEY, how="left")
    # One integer per lap snapshot, computed once. The conditional logit groups on it;
    # building it per retrain from string joins is a Python call per row and is by far
    # the most expensive thing in a sweep.
    df["_snapshot"] = df.groupby(SNAPSHOT, sort=False).ngroup().to_numpy()
    evaluation = period_races(races, period).sort_values("order")
    factory = FACTORIES[config.model]

    fitted: dict[str, object] = {}
    fitted_at = -1
    chunks, fits = [], 0
    started = time.perf_counter()

    for position, race in enumerate(evaluation.itertuples(index=False)):
        train = df[df.order < race.order]
        if train.empty:
            continue
        # Retraining before every race is the realistic cadence; a larger step trades realism
        # for time and is reported in the manifest so the two are never confused.
        if not fitted or (position - fitted_at) >= config.retrain_every:
            weights = sample_weights(train["order"], race.order - 1, config, train["Season"])
            if weights is not None and weights.sum() == 0:
                continue
            probe = factory(numeric, categorical, config)
            group_key = train["_snapshot"].to_numpy() if getattr(probe, "needs_groups", False) else None
            if getattr(probe, "provides_all_targets", False):
                # One fit covers every target: the podium figure is derived from the same scores.
                probe.fit(train[numeric + categorical], train["won"], groups=group_key, sample_weight=weights)
                fitted = dict.fromkeys(TARGETS, probe)
            else:
                for target in TARGETS:
                    model = factory(numeric, categorical, config)
                    kwargs = {}
                    if weights is not None:
                        # A sklearn Pipeline needs the weight addressed to its final step; a
                        # model that is not a Pipeline takes it directly.
                        kwargs[
                            f"{model.steps[-1][0]}__sample_weight" if hasattr(model, "steps") else "sample_weight"
                        ] = weights
                    if getattr(model, "needs_race_order", False):
                        # Which race each training row belongs to, so the model can hold out
                        # whole races rather than a slice of rows.
                        kwargs["order"] = train["order"].to_numpy()
                    model.fit(train[numeric + categorical], train[target], **kwargs)
                    fitted[target] = model
            fitted_at, fits = position, fits + 1

        rows = df[df.order == race.order].copy()
        rows = rows.sort_values(SNAPSHOT)  # the softmax needs each lap's rows contiguous
        row_groups = rows["_snapshot"].to_numpy()
        for target, total in TARGETS.items():
            model = fitted[target]
            if getattr(model, "provides_all_targets", False):
                # Already normalised within the lap by construction; rescaling would undo that.
                rows["win_prob" if target == "won" else "podium_prob"] = model.predict_target(
                    rows[numeric + categorical], target, groups=row_groups
                )
                continue
            raw = pd.Series(model.predict_proba(rows[numeric + categorical])[:, 1], index=rows.index)
            column = "win_prob" if target == "won" else "podium_prob"
            rows[column] = normalise(rows, raw, total) if config.normalise_per_lap else raw
        rows["train_races"] = int(train.groupby(RACE_KEY).ngroups)
        chunks.append(rows)

        if on_race is not None:
            seen = pd.concat(chunks, ignore_index=True)
            late = seen[seen["RaceProgress"] > 0.75]
            leader = (seen["Position"] == 1).astype(float)
            on_race(
                {
                    "races_done": len(chunks),
                    "races_total": len(evaluation),
                    "season": int(race.Season),
                    "round": int(race.Round),
                    "train_races": int(train.groupby(RACE_KEY).ngroups),
                    "this_race/win_brier": float(np.mean((rows["win_prob"] - rows["won"]) ** 2)),
                    "running/win_brier": float(np.mean((seen["win_prob"] - seen["won"]) ** 2)),
                    "running/win_brier_baseline": float(np.mean((leader - seen["won"]) ** 2)),
                    "running/late_win_brier": (
                        float(np.mean((late["win_prob"] - late["won"]) ** 2)) if len(late) else float("nan")
                    ),
                    "running/late_baseline": (
                        float(np.mean(((late["Position"] == 1).astype(float) - late["won"]) ** 2))
                        if len(late)
                        else float("nan")
                    ),
                    "elapsed_s": round(time.perf_counter() - started, 1),
                }
            )
        if verbose and (position + 1) % 10 == 0:
            print(
                f"    {position + 1}/{len(evaluation)} races, {fits} fits, {time.perf_counter() - started:.0f}s",
                flush=True,
            )

    if not chunks:
        raise RuntimeError(f"no races predicted for period {period!r}")
    out = pd.concat(chunks, ignore_index=True)
    out.attrs["fits"] = fits
    out.attrs["seconds"] = time.perf_counter() - started
    # The columns actually trained on, which is not meta["features"]: that is only the F0
    # contract, so a manifest taking its list from there reported 23 features for every run,
    # however many derived ones the config added.
    out.attrs["numeric"] = list(numeric)
    out.attrs["categorical"] = list(categorical)
    return out


# ---------- metrics ----------


def expected_calibration_error(truth: pd.Series, probability: pd.Series, bins: int = 20) -> float:
    """Mean gap between predicted probability and observed rate, weighted by bin size."""
    edges = np.linspace(0, 1, bins + 1)
    index = np.clip(np.digitize(probability, edges[1:-1]), 0, bins - 1)
    total = 0.0
    for b in range(bins):
        mask = index == b
        if not mask.any():
            continue
        total += mask.mean() * abs(probability[mask].mean() - truth[mask].mean())
    return float(total)


def top_pick_accuracy(frame: pd.DataFrame, score: str, label: str = "won") -> float:
    """Share of lap snapshots where the highest scored driver is the real winner."""
    picks = frame.loc[frame.groupby(SNAPSHOT)[score].idxmax()]
    return float(picks[label].mean())


def race_weighted_brier(frame: pd.DataFrame, truth_col: str, prob_col: str) -> tuple[float, pd.Series]:
    """Brier averaged within a lap, then within a race, then across races.

    Pooling every driver-lap row instead lets a long race outweigh a short one, and a race that
    keeps twenty cars running outweigh one that loses half the field by half distance. The unit
    a prediction is made for is the race, so that is the unit the average and the error bars
    should respect. Returns the overall figure and the per-race series behind it, because any
    comparison between two configurations has to be paired on the same races.
    """
    squared = (frame[prob_col].to_numpy() - frame[truth_col].to_numpy()) ** 2
    per_lap = pd.Series(squared, index=pd.MultiIndex.from_frame(frame[SNAPSHOT])).groupby(level=[0, 1, 2]).mean()
    per_race = per_lap.groupby(level=[0, 1]).mean()
    return float(per_race.mean()), per_race


def score_block(frame: pd.DataFrame) -> dict:
    frame = frame.copy()
    frame["leader_win"] = (frame["Position"] == 1).astype(float)
    frame["top3_podium"] = (frame["Position"] <= 3).astype(float)
    block = {"rows": len(frame), "races": int(frame.groupby(RACE_KEY).ngroups)}
    for label, truth_col, model_col, baseline_col in (
        ("win", "won", "win_prob", "leader_win"),
        ("podium", "podium", "podium_prob", "top3_podium"),
    ):
        truth = frame[truth_col]
        block[f"{label}_brier"] = {
            "model": float(brier_score_loss(truth, frame[model_col])),
            "baseline": float(brier_score_loss(truth, frame[baseline_col])),
        }
        # The row-pooled figure above is kept so earlier numbers stay comparable; this one
        # weights every race equally, which is the comparison that survives a change in race
        # length or in how many cars are still running.
        block[f"{label}_brier_race_weighted"] = {
            "model": race_weighted_brier(frame, truth_col, model_col)[0],
            "baseline": race_weighted_brier(frame, truth_col, baseline_col)[0],
        }
        block[f"{label}_logloss"] = {
            "model": float(log_loss(truth, frame[model_col].clip(1e-9, 1 - 1e-9), labels=[0, 1])),
        }
        block[f"{label}_ece"] = {
            "model": expected_calibration_error(truth, frame[model_col]),
            "baseline": expected_calibration_error(truth, frame[baseline_col]),
        }
    block["winner_top_pick"] = {
        "model": top_pick_accuracy(frame, "win_prob"),
        "baseline": top_pick_accuracy(frame, "leader_win"),
    }
    return block


def evaluate(predictions: pd.DataFrame) -> dict:
    """Overall, by race stage, and by season. Every model number sits next to its baseline."""
    stage = pd.cut(predictions["RaceProgress"], [0, *STAGES.values()], labels=list(STAGES), include_lowest=True)
    return {
        "all": score_block(predictions),
        "by_stage": {s: score_block(predictions[stage == s]) for s in STAGES if (stage == s).any()},
        "by_season": {int(s): score_block(g) for s, g in predictions.groupby("Season")},
    }


# ---------- entry point ----------


def git_commit() -> str:
    """The commit this ran from, marked dirty when the working tree differs from it.

    Without the marker a manifest can name a commit whose code is not what actually produced
    the numbers, which is the one thing a run manifest exists to prevent.

    In a container there is no `.git` to ask - the retrain image excludes it on purpose, as 100
    MB of history no job reads - so this fell through to "unknown" and the manifests of the first
    held-out backtests carry nothing in the field that is supposed to make them traceable. The
    image is built with the commit baked into `WHYLAP_CODE_COMMIT` instead, which is checked
    first because where there is no working tree there is also nothing that could have diverged
    from it.
    """
    baked = os.getenv("WHYLAP_CODE_COMMIT", "").strip()
    if baked:
        return baked
    try:
        commit = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
        changed = subprocess.run(
            ["git", "status", "--porcelain"], capture_output=True, text=True, check=True
        ).stdout.strip()
        return f"{commit}-dirty" if changed else commit
    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


def summarise(name: str, block: dict) -> str:
    win, podium, pick = block["win_brier"], block["podium_brier"], block["winner_top_pick"]
    beat = "ok " if win["model"] < win["baseline"] else "LOSES"
    return (
        f"  {name:<12} rows={block['rows']:>6}  win_brier {win['model']:.5f} vs "
        f"{win['baseline']:.5f} {beat}   podium {podium['model']:.5f} vs {podium['baseline']:.5f}   "
        f"top_pick {pick['model']:.4f} vs {pick['baseline']:.4f}"
    )


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", required=True, type=Path, help="processed/<version> folder")
    parser.add_argument("--period", default="validation", choices=["validation", "test", "pool"])
    parser.add_argument("--model", default="logreg", choices=sorted(FACTORIES))
    parser.add_argument("--retrain-every", type=int, default=1)
    parser.add_argument("--weighting", default="uniform", choices=["uniform", "exponential", "era"])
    parser.add_argument("--half-life-races", type=float, default=60.0)
    parser.add_argument("--no-normalise", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--features", default="", help="comma separated extra sets, e.g. F1,F2,F3")
    parser.add_argument("--use-extra", action="store_true", help="also use meta['extra'] columns")
    # Without this the CLI can only run a model on its library defaults, which are not the
    # configurations the sweep selected. An artifact exported from a run of the wrong
    # configuration is worse than no artifact: it carries the chosen model's name.
    parser.add_argument("--params", default=None, help='JSON, e.g. {"n_estimators": 100}')
    parser.add_argument("--wandb", action="store_true", help="also log this run to Weights & Biases")
    parser.add_argument("--wandb-project", default=None)
    parser.add_argument("--out", type=Path, default=None, help="write predictions and metrics here")
    args = parser.parse_args()

    config = Config(
        model=args.model,
        retrain_every=args.retrain_every,
        weighting=args.weighting,
        half_life_races=args.half_life_races,
        normalise_per_lap=not args.no_normalise,
        seed=args.seed,
        features=tuple(s.strip() for s in args.features.split(",") if s.strip()),
        use_extra=args.use_extra,
        params=json.loads(args.params) if args.params else {},
    )
    meta = json.loads((args.data / "_meta_inrace.json").read_text(encoding="utf-8"))
    df = pd.read_parquet(args.data / "inrace.parquet")

    races = race_index(df)
    print(f"data: {len(df):,} rows, {len(races)} races, seasons {races.Season.min()}-{races.Season.max()}")
    print(f"split: pool<={TRAIN_POOL_THROUGH}  validation={VALIDATION_SEASONS}  test={TEST_SEASONS}")
    print(
        f"config: {config.model} features={'+'.join(('F0',) + config.features)} "
        f"retrain_every={config.retrain_every} "
        f"weighting={config.weighting} normalise={config.normalise_per_lap}\n"
    )
    print(f"running expanding window over the {args.period} period...")

    predictions = run(df, meta, config, args.period)
    results = evaluate(predictions)
    # One retrain fits one model per target, so the per-retrain cost already covers both.
    print(
        f"\n{predictions.attrs['fits']} retrains ({len(TARGETS)} models each) in "
        f"{predictions.attrs['seconds']:.0f}s "
        f"({predictions.attrs['seconds'] / max(predictions.attrs['fits'], 1):.1f}s per retrain)\n"
    )

    print(summarise("ALL", results["all"]))
    for stage, block in results["by_stage"].items():
        print(summarise(stage, block))
    for season, block in results["by_season"].items():
        print(summarise(str(season), block))

    if args.out:
        args.out.mkdir(parents=True, exist_ok=True)
        keep = SNAPSHOT + [
            "DriverId",
            "Position",
            "win_prob",
            "podium_prob",
            "won",
            "podium",
            "RaceProgress",
            "train_races",
        ]
        predictions[keep].to_parquet(args.out / "predictions.parquet", index=False)

    manifest = {
        "config": asdict(config),
        "period": args.period,
        "data": str(args.data),
        "data_version": meta.get("version"),
        "data_rows": len(df),
        "features": predictions.attrs["numeric"] + predictions.attrs["categorical"],
        "features_contract": meta["features"],
        "code_commit": git_commit(),
        "fits": predictions.attrs["fits"],
        "seconds": round(predictions.attrs["seconds"], 1),
        "metrics": results,
        "created_at": pd.Timestamp.now(tz="UTC").isoformat(),
    }
    if args.out:
        (args.out / "run.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
        print(f"\nwritten to {args.out}")

    if args.wandb:
        # Imported here so that a missing or unconfigured W&B can never stop an experiment.
        import tracking

        url = tracking.log_run(
            manifest,
            name=args.out.name if args.out else None,
            project=args.wandb_project or tracking.PROJECT,
        )
        print(f"wandb: {url or 'recorded locally (offline, or not configured)'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
