# Pre-race v0.4: expanding window, five models, per-race scores

Built 2026-12-09, after the 2026 season ended (Abu Dhabi, round 23, 6 December).

## What changed

| | prerace-v0.2 (before) | prerace-v0.4 (now) |
|---|---|---|
| Training | fit once on 2018-2022, frozen | **refitted before every race** on every earlier race (expanding window) |
| Races served | 172 (2018-2025, 2018 R14 missing) | **196** (every race 2018-2026) |
| Models | original, expanded (linear + 3-class logistic) | original, expanded, **conditional logit, LightGBM, ensemble** |
| Probabilities | marginal per driver (win need not sum to 1 in a race) | the three new models sum to 1 winner and 3 podium places per race |
| Default | original | **ensemble** (chosen on validation) |
| Per-race evaluation | none | `race_metrics.parquet`: Brier, log loss, hits, MAE per race and model, served at `/api/races/{id}/prerace/scores` |
| Producer | `train_prerace.py` | `train_prerace_expanding.py` (`train.py` with `PRERACE_TRAINER=expanding`, the default) |

## Data

`processed/v0.4/prerace.parquet`: 4,360 driver-race rows, 216 races, built by `process_prerace.py` from three raw sources, the first listed winning when a race is in more than one:

| source | races | how |
|---|---|---|
| `raw/v0.2` (bucket, FastF1) | 2018-2025, 172 | unchanged |
| `raw/v0.3` (DVC, OpenF1 + Ergast) | 2026, 23 | the weekly loop had collected every 2026 race; the repo pointer was 5 races behind the bucket's `pointers/raw.dvc` and was brought up to it |
| `raw/ergast` (DVC, new) | 2017 (20) + 2018 R14 | `src/data-collector/collect_ergast_prerace.py`, results and qualifying from Jolpica |

```bash
DATA_ROOT=<root holding raw/v0.2, raw/v0.3, raw/ergast> DATA_VERSION=v0.4 \
PRERACE_RAW_SOURCES="raw/v0.2,raw/v0.3,raw/ergast" python src/data-processor/process_prerace.py
```

2017 is a **warm-up season**: training rows only, never predicted, so that the first 2018 races are fitted on a full season rather than on one or two races. Ergast's `driverNumber` is a driver's number today (Verstappen is 3), so the collector uses `number`, the car number raced that weekend.

## Protocol

* Before each race from 2018 R1 to 2026 R23, every model is fitted on all races strictly before it. Driver and team histories use only earlier races (`tests/test_prerace_expanding.py` changes later results and checks nothing earlier moves).
* **Validation** 2018-2024 (149 races) is the only period settings are chosen on. **Test** 2025-2026 (47 races) is reported, not used for any choice, including the default.
* Settings grid (validation, win + podium Brier): conditional logit `l2` in {0.003, 0.03, **0.3**}; LightGBM `num_leaves` in {**4**, 8} x `min_child_samples` in {30, **80**}, 300 trees, learning rate 0.03.

## Models

| id | inputs | estimator |
|---|---|---|
| original | grid, qualifying position, recent form (3) | linear position + 3-class logistic |
| expanded | the 10 v0.2 inputs | same |
| condlogit | 12: grid, qualifying position and gap, gap to teammate, team's qualifying pace (3 races), pit-lane start, recent form, team form, and cross-season form, podium rate, DNF rate and team form over the last 10 races | one softmax over the race's drivers, fitted as Plackett-Luce on the top three; podium probability computed exactly from the same strengths |
| lightgbm | the same 12 | 3-class gradient-boosted trees, then normalised within the race (win to 1, podium to 3 capped at 1) |
| ensemble | both | mean of condlogit and lightgbm |

SHAP: exact Shapley values of every win probability over all coalitions of a driver's inputs, the others' inputs held fixed, reference = the training mean (`shap.parquet`; reference + sum = the served probability to 1e-9).

## Results

Validation, 2018-2024 (149 races):

| model | win Brier | podium Brier | winner log loss | win AUC | top pick won | podium picks | finish MAE |
|---|---|---|---|---|---|---|---|
| original | 0.03317 | 0.06871 | 1.552 | 0.942 | 53.7% | 2.04/3 | 3.39 |
| expanded | 0.03304 | 0.06830 | 1.552 | 0.941 | 50.3% | 2.05/3 | 3.36 |
| condlogit | 0.03148 | 0.06822 | 1.373 | 0.955 | 57.7% | 2.03/3 | 3.16 |
| lightgbm | 0.03107 | 0.06882 | 1.344 | 0.951 | 52.3% | 2.05/3 | 3.32 |
| **ensemble** | **0.03049** | **0.06706** | **1.314** | **0.956** | 55.0% | 2.02/3 | 3.16 |
| grid-slot history | 0.03471 | 0.07123 | 1.461 | 0.907 | 49.7% | 2.05/3 | 3.53 |
| grid order | 0.05040 | 0.09543 | 6.954 | 0.735 | 49.7% | 2.05/3 | 3.55 |

Test, 2025-2026 (47 races):

| model | win Brier | podium Brier | winner log loss | win AUC | top pick won | podium picks | finish MAE |
|---|---|---|---|---|---|---|---|
| original | 0.02770 | 0.06368 | 1.186 | 0.969 | 63.8% | 2.02/3 | 3.33 |
| expanded | 0.02727 | 0.07015 | 1.158 | 0.969 | 57.4% | 2.09/3 | 3.31 |
| condlogit | 0.03087 | 0.06528 | 1.336 | 0.968 | 48.9% | 2.00/3 | 3.17 |
| lightgbm | 0.02542 | 0.06287 | 1.043 | 0.977 | 61.7% | 2.02/3 | 3.32 |
| ensemble | 0.02735 | 0.06304 | 1.141 | 0.978 | 63.8% | 2.04/3 | 3.16 |
| grid-slot history | 0.02704 | 0.06406 | 1.182 | 0.942 | 66.0% | 2.02/3 | 3.54 |
| grid order | 0.03252 | 0.09350 | 4.703 | 0.821 | 66.0% | 2.02/3 | 3.43 |

Paired by race (bootstrap over races, 4,000 resamples, 95% intervals of the mean difference in win Brier):

| | validation | test |
|---|---|---|
| ensemble - original | -0.0027 [-0.0041, -0.0013], better in 91/149 | -0.0003 [-0.0022, +0.0016], 23/47 |
| ensemble - grid-slot history | -0.0042 [-0.0063, -0.0021], 95/149 | +0.0004 [-0.0029, +0.0037], 20/47 |
| lightgbm - original | -0.0021 [-0.0042, -0.0001], 87/149 | -0.0023 [-0.0051, +0.0008], 31/47 |
| condlogit - original | -0.0017 [-0.0031, -0.0003], 90/149 | **+0.0032 [+0.0009, +0.0056]**, 18/47 |

What this supports:

* On 2018-2024 the richer models are better than the v0.2 models and the baselines, and the ensemble is best on both Brier scores; those differences hold race by race.
* On 2025-2026 **nothing is shown to beat the simple models or the grid-slot baseline on win Brier**. LightGBM has the best test numbers but its interval contains zero, and choosing it now would be choosing on the test set. The conditional logit is significantly worse on test than on validation: its cross-season form inputs carry 2025 into the 2026 regulation reset (its 2026 win Brier 0.0293 against LightGBM's 0.0236).
* The default stays the ensemble, the validation choice. The per-race scorecard on the Pre-Race page shows every model and both baselines for every race, so the gap is visible rather than averaged away.

Per season (win / podium Brier) is in `metrics.json` under `per_season`.

## Reproduce

```bash
cd src/model-trainer
python train_prerace_expanding.py --data <processed/v0.4/prerace.parquet> --out <models/prerace-v0.4>   # ~15 min
python train_prerace_expanding.py --data ... --out ... --report-only   # rebuild metrics.json from the outputs
pytest tests/test_prerace_expanding.py
```

The run selects settings on validation first (7 expanding-window runs without SHAP), then refits every model before every race with SHAP, and also saves every model fitted on all 216 races (`model.joblib`) for the next race weekend.

## In-race backfill done at the same time

The three in-race release models (conditional logit, LightGBM, EBM, F0+F1, v0.4) were rerun over the test period (2025-2026, refit before every race) with the bucket's full 2026 table, and the three races the bundles lacked (2026 R21 Las Vegas, R22 Qatar, R23 Abu Dhabi) were appended with `scripts/publish_backtest.py --only-new`. The races already served were kept exactly as served: LightGBM reproduced them to 1e-16, but the conditional logit's optimiser landed up to 0.024 away on 17 races, and their explanation packs were verified against the served numbers to 1e-6. Replay tracks and explanation packs for all three models were built for R21-R23 (every refit reproduced the published probabilities to 1e-6). `release.json` keeps its 2024 R20 verification and has the new file hashes. `scripts/release_manifest.py` cannot rebuild it any more: it looks for `<race>-<model>.json` and the packs are now `.json.gz`, so it reports every model as unexplained.

Races still without in-race data, and why:

| race | gap | cause |
|---|---|---|
| 2021 R12 Belgium | no in-race predictions | 3 laps behind the safety car; excluded by the quality gate, nothing to predict |
| 2025 R06 Miami | no in-race predictions (v0.4 models) | 35% of FastF1 lap rows have no tyre data; excluded by the quality gate. OpenF1 has the stints, so it could be recollected |
| 2026 R06 Monaco | no track animation | OpenF1 has no car position after 13:09 UTC (six minutes in) for any car; the predictions are served |
| 2024: 6 races | some explanation packs | unchanged, see `docs/REPLAY_BACKFILL.md` |
