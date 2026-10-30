"""Run a strict chronological WhyLap sequence feasibility experiment and record it in W&B.

Every fold trains only on races before the evaluated race. Seasons after the evaluated season are
removed by Parquet predicate pushdown, so 2025-2026 are never materialised. Outputs are written to
`--out` (run.json, predictions.parquet, forecasts.parquet) and to W&B (online, or offline with a
`wandb sync` directory when the service is unreachable).
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import platform
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from types import SimpleNamespace

import lightgbm as lgb
import numpy as np
import pandas as pd

from provenance import code_state, sha256
from research_tracking import Tracker, flatten
from sequence_model import (
    FORECAST_FEATURES,
    RACE,
    SNAPSHOT,
    STATE_FEATURES,
    CausalWindowMLP,
    Standardizer,
    build_windows,
    forecast_metrics,
    grouped_softmax,
    load_history,
    paired_bootstrap,
    score_predictions,
    split_prior,
)

HERE = Path(__file__).resolve().parent
NEURAL = ["scratch_winner", "pretrain_finetune", "pretrain_smalllr", "pretrain_frozen", "joint_multitask"]
FORECASTERS = ["pretrain_only", "pretrain_finetune", "pretrain_smalllr", "pretrain_frozen", "joint_multitask"]
BASELINE_SETS = {
    "deployment_comparable_f0f1": ["condlogit", "lightgbm", "ebm"],
    "verified_best": ["condlogit", "lightgbm_f2", "ebm"],
}
SNAPSHOT_SEMANTICS = (
    "lap-aligned retrospective comparison: a snapshot is every driver row with the same LapNumber; "
    "not a wall-clock as-of (live-safe) evaluation"
)


@dataclass
class Settings:
    history: int = 4
    hidden: int = 24
    seed: int = 17
    optimizer: str = "adam"
    winner_epochs: int = 8
    winner_lr: float = 0.003
    pretrain_epochs: int = 5
    pretrain_lr: float = 0.003
    finetune_encoder_scale: float = 0.25
    smalllr_encoder_scale: float = 0.02
    lambdas: list[float] = field(default_factory=lambda: [0.25, 1.0, 4.0])
    inner_val_races: int = 8
    tree: dict = field(
        default_factory=lambda: {
            "n_estimators": 100,
            "num_leaves": 31,
            "min_child_samples": 400,
            "reg_lambda": 1.0,
            "learning_rate": 0.05,
        }
    )


def normalise_raw(raw: np.ndarray, frame: pd.DataFrame) -> np.ndarray:
    codes = pd.factorize(pd.MultiIndex.from_frame(frame[SNAPSHOT]), sort=False)[0]
    return grouped_softmax(np.log(np.clip(raw, 1e-8, 1)), codes)


def prepare(train: pd.DataFrame, evaluate: pd.DataFrame, history: int) -> SimpleNamespace:
    """Windows and scalers for one split. Everything is fit on `train` only."""
    train_table = build_windows(train, history=history)
    eval_table = build_windows(evaluate, history=history)
    x_scaler = Standardizer.fit(train_table.values)
    target_scaler = Standardizer.fit(np.where(train_table.next_mask > 0, train_table.next_delta, np.nan))
    y_next = np.where(train_table.next_mask > 0, target_scaler.transform(train_table.next_delta), 0.0)
    return SimpleNamespace(
        train=train_table,
        eval=eval_table,
        x_scaler=x_scaler,
        target_scaler=target_scaler,
        x_train=x_scaler.transform(train_table.values),
        x_eval=x_scaler.transform(eval_table.values),
        y_next=y_next,
    )


def fit_joint_model(prep: SimpleNamespace, s: Settings, lam: float) -> tuple[CausalWindowMLP, list]:
    model = CausalWindowMLP(prep.x_train.shape[1], hidden=s.hidden, seed=s.seed)
    losses = model.fit_joint(
        prep.x_train,
        prep.train.frame,
        prep.y_next,
        prep.train.next_mask,
        lam=lam,
        epochs=s.winner_epochs,
        lr=s.winner_lr,
        seed=s.seed,
        optimizer=s.optimizer,
    )
    return model, losses


def select_lambda(train: pd.DataFrame, s: Settings) -> tuple[float, list[dict]]:
    """Choose lambda on the latest `inner_val_races` races of the fold's own history.

    The evaluated race is never involved. The criterion is the primary task (race-weighted win
    Brier); the inner forecast skill is recorded so the trade-off is visible, not optimised.
    """
    races = train[RACE].drop_duplicates().sort_values(RACE)
    held = races.tail(s.inner_val_races)
    in_held = train.set_index(RACE).index.isin(pd.MultiIndex.from_frame(held))
    prep = prepare(train[~in_held], train[in_held], s.history)
    rows = []
    for lam in s.lambdas:
        model, losses = fit_joint_model(prep, s, lam)
        metrics, _ = score_predictions(prep.eval.frame, model.predict_winner(prep.x_eval, prep.eval.frame))
        forecast = forecast_metrics(prep.eval, prep.target_scaler.inverse(model.predict_delta(prep.x_eval)))
        rows.append(
            {
                "lambda": lam,
                "inner_val_races": int(len(held)),
                "inner_race_weighted_brier": metrics["race_weighted_brier"],
                "inner_row_brier": metrics["row_brier"],
                "inner_position_rmse_skill": forecast["Position"].get("model_rmse_skill_vs_persistence"),
                "inner_gap_rmse_skill": forecast["GapToLeader"].get("model_rmse_skill_vs_persistence"),
                "final_win_nll": losses[-1]["win_nll"],
                "final_next_mse": losses[-1]["next_mse"],
            }
        )
    chosen = min(rows, key=lambda r: r["inner_race_weighted_brier"])["lambda"]
    return chosen, rows


def fit_fold(data: pd.DataFrame, season: int, round_: int, s: Settings) -> tuple[pd.DataFrame, SimpleNamespace, dict]:
    started = time.perf_counter()
    # The race split happens before any windows, scaling, or next-state targets are made.
    train, evaluate = split_prior(data, season, round_)
    if evaluate.empty:
        raise ValueError(f"no evaluation race {season}-{round_:02d}")
    prep = prepare(train, evaluate, s.history)
    probabilities, forecasts, losses = {}, {}, {}

    scratch, losses["scratch_winner"] = fit_joint_model(prep, s, 0.0)
    probabilities["scratch_winner"] = scratch.predict_winner(prep.x_eval, prep.eval.frame)

    pretrained = CausalWindowMLP(prep.x_train.shape[1], hidden=s.hidden, seed=s.seed)
    losses["pretrain_next_mse"] = pretrained.pretrain(
        prep.x_train,
        prep.y_next,
        prep.train.next_mask,
        epochs=s.pretrain_epochs,
        lr=s.pretrain_lr,
        seed=s.seed,
        optimizer=s.optimizer,
    )
    forecasts["pretrain_only"] = pretrained.predict_delta(prep.x_eval)
    for name, scale in (
        ("pretrain_finetune", s.finetune_encoder_scale),
        ("pretrain_smalllr", s.smalllr_encoder_scale),
        ("pretrain_frozen", 0.0),
    ):
        model = pretrained.copy()
        losses[name] = model.fit_winner(
            prep.x_train,
            prep.train.frame,
            epochs=s.winner_epochs,
            lr=s.winner_lr,
            encoder_lr_scale=scale,
            seed=s.seed,
            optimizer=s.optimizer,
        )
        probabilities[name] = model.predict_winner(prep.x_eval, prep.eval.frame)
        # The forecast head is untouched by winner fine-tuning, so any change here is forgetting.
        forecasts[name] = model.predict_delta(prep.x_eval)

    lam, inner = select_lambda(train, s)
    joint, losses["joint_multitask"] = fit_joint_model(prep, s, lam)
    probabilities["joint_multitask"] = joint.predict_winner(prep.x_eval, prep.eval.frame)
    forecasts["joint_multitask"] = joint.predict_delta(prep.x_eval)

    tree = lgb.LGBMClassifier(**s.tree, verbosity=-1, random_state=s.seed, n_jobs=8, deterministic=True, force_row_wise=True)
    tree.fit(prep.x_train, prep.train.frame.won.to_numpy())
    probabilities["history_lightgbm"] = normalise_raw(tree.predict_proba(prep.x_eval)[:, 1], prep.eval.frame)

    # Controlled history ablation: the same tree and field context, with the current lap only.
    current_only = prepare(train, evaluate, 1)
    keys = SNAPSHOT + ["DriverId"]
    if not current_only.eval.frame[keys].equals(prep.eval.frame[keys]):
        raise RuntimeError("history=1 windows are not row-aligned with the main windows")
    tree1 = lgb.LGBMClassifier(**s.tree, verbosity=-1, random_state=s.seed, n_jobs=8, deterministic=True, force_row_wise=True)
    tree1.fit(current_only.x_train, current_only.train.frame.won.to_numpy())
    probabilities["history1_lightgbm"] = normalise_raw(tree1.predict_proba(current_only.x_eval)[:, 1], prep.eval.frame)

    forecasts = {name: prep.target_scaler.inverse(value) for name, value in forecasts.items()}
    output = prep.eval.frame[SNAPSHOT + ["DriverId", "won", "RaceProgress", "Position"]].copy()
    for name, value in probabilities.items():
        output[name] = value
    block = SimpleNamespace(
        frame=prep.eval.frame[SNAPSHOT + ["DriverId"]].copy(),
        next_delta=prep.eval.next_delta,
        next_mask=prep.eval.next_mask,
        prev_delta=prep.eval.prev_delta,
        prev_mask=prep.eval.prev_mask,
        current=prep.eval.current,
        predictions=forecasts,
    )
    diagnostics = {
        "season": season,
        "round": round_,
        "train_races": int(train.groupby(RACE, observed=True).ngroups),
        "train_rows": int(len(train)),
        "eval_rows": int(len(evaluate)),
        "max_train_season": int(train.Season.max()),
        "lambda_selected": lam,
        "lambda_inner_validation": inner,
        "final_losses": {
            name: (value[-1] if not isinstance(value[-1], dict) else value[-1]) for name, value in losses.items()
        },
        "win": {name: score_predictions(output, value)[0] for name, value in probabilities.items()},
        "forecast": {name: forecast_metrics(block, value) for name, value in forecasts.items()},
        "forecast_baselines": forecast_metrics(block, None),
        "seconds": time.perf_counter() - started,
    }
    return output, block, diagnostics


def fold_fingerprint(s: Settings, data_sha: str) -> str:
    """Identifies a fold's fitted outputs: settings, data, and the code that fits them."""
    payload = json.dumps(
        {
            "settings": asdict(s),
            "data_sha256": data_sha,
            "sequence_model": sha256(HERE / "sequence_model.py"),
            "fit_fold": sha256_text(inspect.getsource(fit_fold) + inspect.getsource(select_lambda) + inspect.getsource(prepare)),
        },
        sort_keys=True,
    )
    return hashlib.sha256(payload.encode()).hexdigest()[:16]


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


def cached_fold(data: pd.DataFrame, season: int, round_: int, s: Settings, root: Path):
    """fit_fold, memoised on disk. Deterministic seeds make a cached fold identical to a refit."""
    here = root / f"{season}-{round_:02d}"
    if (here / "diagnostics.json").exists():
        output = pd.read_parquet(here / "output.parquet")
        arrays = np.load(here / "forecast.npz")
        block = SimpleNamespace(
            frame=pd.read_parquet(here / "forecast_keys.parquet"),
            **{k: arrays[k] for k in ("next_delta", "next_mask", "prev_delta", "prev_mask", "current")},
            predictions={k[len("pred_"):]: arrays[k] for k in arrays.files if k.startswith("pred_")},
        )
        fold = json.loads((here / "diagnostics.json").read_text(encoding="utf-8"))
        fold["cached"] = True
        return output, block, fold
    output, block, fold = fit_fold(data, season, round_, s)
    here.mkdir(parents=True, exist_ok=True)
    output.to_parquet(here / "output.parquet", index=False)
    block.frame.to_parquet(here / "forecast_keys.parquet", index=False)
    np.savez(
        here / "forecast.npz",
        next_delta=block.next_delta,
        next_mask=block.next_mask,
        prev_delta=block.prev_delta,
        prev_mask=block.prev_mask,
        current=block.current,
        **{f"pred_{k}": v for k, v in block.predictions.items()},
    )
    (here / "diagnostics.json").write_text(json.dumps(fold, indent=2), encoding="utf-8")
    fold["cached"] = False
    return output, block, fold


def attach_fixed(output: pd.DataFrame, fixed: dict[str, Path]) -> tuple[pd.DataFrame, dict]:
    sources = {}
    for name, path in fixed.items():
        predictions = pd.read_parquet(path, columns=SNAPSHOT + ["DriverId", "win_prob"])
        before = len(output)
        output = output.merge(predictions.rename(columns={"win_prob": name}), on=SNAPSHOT + ["DriverId"], how="left")
        if output[name].isna().any() or len(output) != before:
            raise ValueError(f"fixed baseline {name} does not align one-to-one with the evaluated rows")
        sources[name] = {"path": str(path), "sha256": sha256(path)}
        manifest = Path(path).parent / "manifest.json"
        if manifest.exists():
            sources[name]["manifest_sha256"] = sha256(manifest)
    output["leader_rule"] = (output.Position == 1).astype(float)
    return output, sources


def pooled_forecast(blocks: list[SimpleNamespace]) -> dict:
    merged = SimpleNamespace(
        next_delta=np.concatenate([b.next_delta for b in blocks]),
        next_mask=np.concatenate([b.next_mask for b in blocks]),
        prev_delta=np.concatenate([b.prev_delta for b in blocks]),
        prev_mask=np.concatenate([b.prev_mask for b in blocks]),
        current=np.concatenate([b.current for b in blocks]),
    )
    out = {"baselines": forecast_metrics(merged, None)}
    for name in FORECASTERS:
        out[name] = forecast_metrics(merged, np.concatenate([b.predictions[name] for b in blocks]))
    return out


def forecast_race_wins(folds: list[dict]) -> dict:
    """How many races each forecaster beats persistence on, per target and per error metric."""
    wins = {}
    for name in FORECASTERS:
        wins[name] = {}
        for target in ("Position", "GapToLeader", "PaceRel3", "TyreLife"):
            blocks = [f["forecast"][name][target] for f in folds if f["forecast"][name][target].get("model_mae") is not None]
            for metric in ("mae", "rmse"):
                wins[name][f"{target}_{metric}_races_beating_persistence"] = int(
                    sum(b[f"model_{metric}"] < b[f"persistence_{metric}"] for b in blocks)
                )
            wins[name][f"{target}_races"] = len(blocks)
    return wins


def forecast_frame(blocks: list[SimpleNamespace]) -> pd.DataFrame:
    parts = []
    for b in blocks:
        part = b.frame.reset_index(drop=True).copy()
        for i, target in enumerate(FORECAST_FEATURES):
            part[f"actual_delta_{target}"] = np.where(b.next_mask[:, i] > 0, b.next_delta[:, i], np.nan)
            for name, value in b.predictions.items():
                part[f"{name}_delta_{target}"] = value[:, i]
        parts.append(part)
    return pd.concat(parts, ignore_index=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path, required=True, help="processed/v0.4 directory")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--season", type=int, default=2024, help="evaluated season; later seasons are never read")
    parser.add_argument("--rounds", default="1,12,24", help="comma list, or 'all'")
    parser.add_argument("--stage", default="engineering-screen", choices=["engineering-screen", "full-validation", "development"])
    parser.add_argument("--history", type=int, default=4)
    parser.add_argument("--hidden", type=int, default=24)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument("--optimizer", default="adam", choices=["sgd", "adam"])
    parser.add_argument("--winner-epochs", type=int, default=8)
    parser.add_argument("--winner-lr", type=float, default=0.003)
    parser.add_argument("--pretrain-epochs", type=int, default=5)
    parser.add_argument("--pretrain-lr", type=float, default=0.003)
    parser.add_argument("--lambdas", default="0.25,1,4", help="joint-loss weights chosen per fold on inner history")
    parser.add_argument("--inner-val-races", type=int, default=8)
    parser.add_argument("--baseline-root", type=Path, default=Path("data/artifacts"))
    parser.add_argument("--fixed", action="append", default=[], help="extra fixed baseline as name=path/predictions.parquet")
    parser.add_argument("--no-default-fixed", action="store_true", help="skip the repository condlogit/LightGBM artifacts")
    parser.add_argument("--wandb", action="store_true", help="record the run in Weights & Biases")
    parser.add_argument("--wandb-project", default="whylap-sequence")
    parser.add_argument("--wandb-mode", default="online", choices=["online", "offline", "disabled"])
    parser.add_argument("--name", default=None, help="W&B group / run name; defaults to the output directory name")
    parser.add_argument("--cache-dir", type=Path, default=HERE / "results" / "fold-cache")
    parser.add_argument("--fit-only", action="store_true", help="fill the fold cache; score and log nothing")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    started = time.perf_counter()
    s = Settings(
        history=args.history,
        hidden=args.hidden,
        seed=args.seed,
        optimizer=args.optimizer,
        winner_epochs=args.winner_epochs,
        winner_lr=args.winner_lr,
        pretrain_epochs=args.pretrain_epochs,
        pretrain_lr=args.pretrain_lr,
        lambdas=[float(x) for x in args.lambdas.split(",") if x],
        inner_val_races=args.inner_val_races,
    )
    source = args.data / "inrace.parquet"
    # Predicate pushdown: seasons after the evaluated one are never materialised in this process.
    data = load_history(source, max_season=args.season)
    available = sorted(int(r) for r in data.loc[data.Season == args.season, "Round"].unique())
    rounds = available if args.rounds == "all" else [int(x) for x in args.rounds.split(",") if x]
    fixed: dict[str, Path] = {}
    if not args.no_default_fixed:
        fixed["condlogit"] = args.baseline_root / "inrace-condlogit-f0f1-v0.4" / "predictions.parquet"
        fixed["lightgbm"] = args.baseline_root / "inrace-lightgbm-f0f1-v0.4" / "predictions.parquet"
    for item in args.fixed:
        name, path = item.split("=", 1)
        fixed[name] = Path(path)

    name = args.name or args.out.name
    data_sha = sha256(source)
    fixed_sha = {k: sha256(v) for k, v in fixed.items()}
    config = {
        "settings": asdict(s),
        "season": args.season,
        "rounds": rounds,
        "stage": args.stage,
        "state_features": STATE_FEATURES,
        "forecast_features": FORECAST_FEATURES,
        "data_path": str(source),
        "data_sha256": data_sha,
        "data_filter": f"pyarrow predicate pushdown Season <= {args.season}",
        "max_season_materialised": int(data.Season.max()),
        "test_seasons_opened": [],
        "fixed_baseline_sha256": fixed_sha,
        "snapshot_semantics": SNAPSHOT_SEMANTICS,
        "code_state": code_state(),
    }
    tags = ["sequence-feasibility", args.stage, "retrospective-lap-aligned", "suite"]
    wandb_mode = args.wandb_mode if args.wandb else "disabled"
    suite = Tracker.start(wandb_mode, args.wandb_project, f"{name}/suite", name, "suite", tags, config)

    fingerprint = fold_fingerprint(s, data_sha)
    cache_root = args.cache_dir / fingerprint
    config["fold_cache_fingerprint"] = fingerprint
    if args.fit_only:
        # Fill the fold cache without scoring anything, so no validation number is seen early.
        for round_ in rounds:
            _, _, fold = cached_fold(data, args.season, round_, s, cache_root)
            print(f"fold {args.season}-{round_:02d} cached ({fold['seconds']:.0f}s, cached={fold['cached']})", flush=True)
        return

    chunks, blocks, folds = [], [], []
    for step, round_ in enumerate(rounds):
        print(f"fold {args.season}-{round_:02d}", flush=True)
        chunk, block, fold = cached_fold(data, args.season, round_, s, cache_root)
        chunks.append(chunk)
        blocks.append(block)
        folds.append(fold)
        print(
            f"  {fold['seconds']:.0f}s cached={fold['cached']} lambda={fold['lambda_selected']} "
            + " ".join(f"{k}={v['race_weighted_brier']:.5f}" for k, v in fold["win"].items()),
            flush=True,
        )
        suite.log(
            flatten(
                "fold",
                {
                    "season": fold["season"],
                    "round": fold["round"],
                    "train_races": fold["train_races"],
                    "train_rows": fold["train_rows"],
                    "eval_rows": fold["eval_rows"],
                    "runtime_s": fold["seconds"],
                    "from_cache": fold["cached"],
                    "lambda_selected": fold["lambda_selected"],
                    "win": fold["win"],
                    "forecast": fold["forecast"],
                    "forecast_baselines": fold["forecast_baselines"],
                },
            ),
            step=step,
        )

    output = pd.concat(chunks, ignore_index=True)
    output, fixed_sources = attach_fixed(output, fixed)
    models = ["leader_rule", *fixed, "history1_lightgbm", "history_lightgbm", *NEURAL]
    metrics, per_race = {}, {}
    for model in models:
        metrics[model], per_race[model] = score_predictions(output, output[model].to_numpy())
    candidates = ["history_lightgbm", *NEURAL]
    references = [m for m in ("leader_rule", *fixed, "history1_lightgbm", "history_lightgbm", "scratch_winner") if m in per_race]
    comparisons = {
        kind: {
            f"{c}_vs_{b}": paired_bootstrap(per_race[c][kind], per_race[b][kind], seed=args.seed)
            for c in candidates
            for b in references
            if c != b
        }
        for kind in ("race_weighted", "row")
    }
    forecast_pooled = pooled_forecast(blocks)
    forecast_wins = forecast_race_wins(folds)

    args.out.mkdir(parents=True, exist_ok=True)
    predictions_path = args.out / "predictions.parquet"
    forecasts_path = args.out / "forecasts.parquet"
    output.to_parquet(predictions_path, index=False)
    forecast_frame(blocks).to_parquet(forecasts_path, index=False)
    per_race_table = pd.concat(
        {m: per_race[m] for m in models}, names=["model", "Season", "Round"]
    ).reset_index()
    result = {
        "status": {
            "engineering-screen": "engineering_screen_not_unbiased_final_evaluation",
            "full-validation": "full_2024_validation_expanding_window",
            "development": "development_on_pre_validation_seasons",
        }[args.stage],
        "test_seasons_opened": [],
        "test_seasons_opened_basis": "pyarrow predicate pushdown in load_history; max season materialised recorded below",
        "snapshot_semantics": SNAPSHOT_SEMANTICS,
        "forecast_semantics": "next-lap outputs are forecasts, not attributions or causal explanations",
        "data": {
            "path": str(source),
            "sha256": data_sha,
            "filter": config["data_filter"],
            "max_season_materialised": config["max_season_materialised"],
        },
        "baseline_sources": fixed_sources,
        "baseline_sets": {k: [m for m in v if m in fixed] for k, v in BASELINE_SETS.items()},
        "config": config,
        "runtime": {"python": sys.version, "platform": platform.platform(), "seconds": time.perf_counter() - started},
        "wandb": suite.info(),
        "folds": folds,
        "metrics": metrics,
        "per_race": per_race_table.to_dict(orient="records"),
        "paired_race_bootstrap": comparisons,
        "forecast_pooled": forecast_pooled,
        "forecast_race_wins": forecast_wins,
        "outputs": {"predictions_sha256": sha256(predictions_path), "forecasts_sha256": sha256(forecasts_path)},
    }
    run_json = args.out / "run.json"
    run_json.write_text(json.dumps(result, indent=2), encoding="utf-8")

    suite.summary(flatten("metrics", metrics))
    suite.summary(flatten("forecast", forecast_pooled))
    suite.summary(flatten("forecast_race_wins", forecast_wins))
    suite.summary(
        {
            f"paired/{kind}/{key}/{field_}": value
            for kind, block in comparisons.items()
            for key, cmp in block.items()
            for field_, value in (
                ("mean", cmp["mean_candidate_minus_baseline"]),
                ("ci_lo", cmp["ci95"][0]),
                ("ci_hi", cmp["ci95"][1]),
                ("wins", cmp["candidate_wins"]),
                ("races", cmp["races"]),
            )
        }
    )
    suite.table("per_race_brier", per_race_table)
    suite.table(
        "paired_comparisons",
        pd.DataFrame(
            [
                {"kind": kind, "comparison": key, "mean": c["mean_candidate_minus_baseline"],
                 "ci_lo": c["ci95"][0], "ci_hi": c["ci95"][1], "wins": c["candidate_wins"], "races": c["races"]}
                for kind, block in comparisons.items()
                for key, c in block.items()
            ]
        ),
    )
    suite.table("lambda_inner_validation", pd.DataFrame(
        [{"round": f["round"], **row, "selected": row["lambda"] == f["lambda_selected"]}
         for f in folds for row in f["lambda_inner_validation"]]
    ))
    suite.artifact(
        f"{name.replace('/', '-')}-outputs",
        "sequence-experiment",
        {
            "run.json": run_json,
            "predictions.parquet": predictions_path,
            "forecasts.parquet": forecasts_path,
            "README.md": HERE / "README.md",
            "PROTOCOL.md": HERE / "PROTOCOL.md",
            "BASELINES.md": HERE / "BASELINES.md",
            **{f"code/{p.name}": p for p in sorted(HERE.glob("*.py"))},
        },
        {"stage": args.stage, "test_seasons_opened": [], "data_sha256": data_sha},
    )
    runs = {"suite": suite.info()}
    suite.finish()

    # One short run per model so W&B can filter and compare by variant tag.
    for model in models:
        role = "candidate" if model in candidates else "reference"
        run = Tracker.start(
            wandb_mode,
            args.wandb_project,
            f"{name}/{model}",
            name,
            role,
            ["sequence-feasibility", args.stage, "retrospective-lap-aligned", f"variant:{model}", role],
            {**config, "variant": model, "suite_run_id": runs["suite"].get("id")},
        )
        for step, ((season, round_), row) in enumerate(per_race[model].iterrows()):
            run.log(
                {
                    "race/season": season,
                    "race/round": round_,
                    "race/race_weighted_brier": row["race_weighted"],
                    "race/row_brier": row["row"],
                },
                step=step,
            )
        run.summary(flatten("metrics", metrics[model]))
        run.summary(
            {
                f"paired/{kind}/vs_{key.split('_vs_')[1]}/{f}": v
                for kind, block in comparisons.items()
                for key, c in block.items()
                if key.startswith(f"{model}_vs_")
                for f, v in (("mean", c["mean_candidate_minus_baseline"]), ("ci_lo", c["ci95"][0]),
                             ("ci_hi", c["ci95"][1]), ("wins", c["candidate_wins"]))
            }
        )
        if model in forecast_pooled:
            run.summary(flatten("forecast", forecast_pooled[model]))
        runs[model] = run.info()
        run.finish()
    (args.out / "wandb_runs.json").write_text(json.dumps(runs, indent=2), encoding="utf-8")

    summary = {m: {k: metrics[m][k] for k in ("race_weighted_brier", "row_brier", "top_pick")} for m in models}
    print(json.dumps({"metrics": summary, "wandb": runs["suite"]}, indent=2), flush=True)


if __name__ == "__main__":
    main()
