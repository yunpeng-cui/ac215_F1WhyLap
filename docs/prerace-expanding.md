# Pre-race v0.4 / v0.5: expanding window, five models, per-race scores, calibration

Built 2026-12-09, after the 2026 season ended (Abu Dhabi, round 23, 6 December). **v0.5 is served**; it is v0.4 plus calibration, and v0.4 stays published for comparison. The v0.5 section is first; everything after it describes v0.4 and still holds for v0.5 except where v0.5 says otherwise.

## v0.5: what was tried after v0.4, and what was kept

v0.4's weak spot was 2025-2026, and especially the 2026 regulation reset, where the conditional logit's cross-season inputs carried 2025 into new cars. Three remedies, each an expanding-window run on 2018-2024 only (the same hyperparameters as v0.4, `--base-settings`), chosen by win + podium Brier:

| remedy | options | validation result | kept |
|---|---|---|---|
| **era reset** at a regulation change (2022, 2026) | none / clear team history / clear team and driver history | none 0.0305 + 0.0671, team 0.0305 + 0.0672, all 0.0308 + 0.0673 (ensemble win + podium Brier) | no |
| **recency weighting** (sample weight halving every *h* races) | none / *h* = 40 / *h* = 100, per model | *h* = 40 lowers each model's win Brier by ~0.0003 and raises its podium Brier by about the same | no |
| **calibration** (temperature) | off / on | ensemble 0.03049 -> **0.02972** win, 0.06706 -> 0.06734 podium | **yes** |

Validation has one regulation change (2022), so the era reset was judged on a single event and its verdict is weak in both directions; 2026, the change that motivated it, is in the test period and was not looked at to decide.

**Calibration.** Before each race, each of the conditional logit and LightGBM gets an exponent *a* fitted on its own earlier forecasts only (minimum win Brier over *a* in 0.5-2.0; *a* = 1 until 20 races have been forecast): win = P^a / sum P^a, podium recomputed from the same Plackett-Luce strengths (conditional logit) or as normalised P_podium^a (LightGBM). The ensemble averages the calibrated two. SHAP explains the calibrated, served probability. The fitted exponents say what was wrong: the conditional logit settles at **1.7-1.8** (its L2 penalty made it too cautious; sharpening it is most of the gain), LightGBM at 0.8-1.1.

v0.5 results (validation 2018-2024, 149 races / test 2025-2026, 47 races):

| model | win Brier | podium Brier | winner log loss | win AUC | top pick won | podium picks | finish MAE |
|---|---|---|---|---|---|---|---|
| ensemble (default), validation | **0.02972** | **0.06734** | **1.283** | 0.956 | 55.7% | 2.02/3 | 3.16 |
| condlogit, validation | 0.02970 | 0.06999 | 1.303 | 0.954 | 57.7% | 2.03/3 | 3.16 |
| lightgbm, validation | 0.03125 | 0.06904 | 1.363 | 0.949 | 52.3% | 2.05/3 | 3.32 |
| original, validation | 0.03317 | 0.06871 | 1.552 | 0.942 | 53.7% | 2.04/3 | 3.39 |
| grid-slot history, validation | 0.03471 | 0.07123 | 1.461 | 0.907 | 49.7% | 2.05/3 | 3.53 |
| ensemble (default), test | 0.02588 | 0.06324 | 1.030 | 0.977 | 66.0% | 2.02/3 | 3.16 |
| condlogit, test | 0.02814 | 0.06724 | 1.143 | 0.968 | 48.9% | 2.00/3 | 3.17 |
| lightgbm, test | **0.02524** | **0.06302** | **1.027** | 0.977 | 61.7% | 2.02/3 | 3.32 |
| original, test | 0.02770 | 0.06368 | 1.186 | 0.969 | 63.8% | 2.02/3 | 3.33 |
| grid-slot history, test | 0.02704 | 0.06406 | 1.182 | 0.942 | 66.0% | 2.02/3 | 3.54 |

Paired by race, ensemble v0.5 minus ensemble v0.4 (bootstrap, 95% interval):

| | validation | test |
|---|---|---|
| win Brier | -0.0008 [-0.0014, -0.0002], better in 88/149 | **-0.0014 [-0.0025, -0.0003], better in 31/47** |
| podium Brier | +0.0003 [-0.0005, +0.0011] | +0.0002 [-0.0016, +0.0021] |
| winner log loss | -0.032 [-0.059, -0.000] | **-0.112 [-0.142, -0.078], better in 40/47** |

So calibration is an improvement that was chosen on validation and holds on the untouched test races. Against the simple references on test it narrows the gap rather than closing the question: ensemble minus original -0.0018 [-0.0043, +0.0007], minus grid-slot history -0.0010 [-0.0045, +0.0025] (win Brier).

```bash
python train_prerace_expanding.py --data <prerace.parquet> --out <models/prerace-v0.5> --version prerace-v0.5 \
  --base-settings '{"condlogit": {"l2": 0.3}, "lightgbm": {"num_leaves": 4, "min_child_samples": 80}}'   # ~35 min
```

Without `--base-settings` the hyperparameter grid runs first. `metrics.json` records every candidate under `selection.robustness`, and `race_metrics.parquet` the exponent used for every race (`temperature`).

## Neural conditional logit: tried, not adopted

`NNLogit` (in `train_prerace_expanding.py`) is the conditional logit's linear utility plus a one-hidden-layer MLP, `u = x.beta + w2.tanh(W1'x + b1)`, fitted with the same Plackett-Luce top-three likelihood (hand-derived gradients, L-BFGS, five starting points averaged; the training image needs no deep-learning framework). With the MLP at zero it *is* the conditional logit, so anything it adds is what the hidden layer learned. It was refitted before every race and calibrated exactly like the served models, five configurations in parallel (`run_prerace_nn_experiment.py`, ~10-35 min each), chosen on 2018-2024 only:

| hidden units, L2 | network alone (win / podium Brier, validation) | network + conditional logit + LightGBM | network + LightGBM |
|---|---|---|---|
| 8, 0.3 | 0.02979 / 0.06990 | 0.02958 / 0.06773 | **0.02979 / 0.06736** |
| 8, 0.03 | 0.03374 / 0.07175 | 0.03045 / 0.06787 | 0.03178 / 0.06925 |
| 8, 0.003 | 0.03766 / 0.07808 | 0.03103 / 0.06852 | 0.03304 / 0.07102 |
| 16, 0.03 | 0.03386 / 0.07118 | 0.03044 / 0.06767 | 0.03181 / 0.06898 |
| 16, 0.003 | 0.03882 / 0.08224 | 0.03093 / 0.06914 | 0.03304 / 0.07202 |
| served v0.5 ensemble (conditional logit + LightGBM) | | **0.02972 / 0.06734** | |

The pattern is the answer: wherever the penalty lets the hidden layer do anything, the forecast gets worse (overfitting ~150 races of ~20 drivers), and where it does not, the network is the conditional logit again (0.02979 against 0.02970). The best candidate, network + LightGBM, is +0.00007 win Brier against the served ensemble on validation ([+0.00001, +0.00013], 64/149 races better) and identical on test (+0.00001 [-0.00003, +0.00005]). Not adopted. The bottleneck is what is known before the start, not the shape of the function fitted to it. Evidence: `docs/evidence/prerace-nn/`.

```bash
python run_prerace_nn_experiment.py --data <prerace.parquet> --served data/artifacts/prerace-v0.5 --out <dir>
```

## The weekly loop's pointers

The weekly cloud job reads `gs://ac215-f1whylap-data/pointers/{raw,processed}.dvc`, not git. They were updated on 2026-12-09 to the pointers in this branch (raw adds `raw/ergast`; processed adds `processed/v0.4/prerace.parquet`, `_meta_prerace.json`, `prerace_excluded.json`). The previous ones are at `pointers/history/2026-12-07-before-prerace-*.dvc`. The job's merge step rewrites only the in-race files, so the pre-race table survives its runs; it does not *refresh* it - after a new race, rerun `process_prerace.py` and `train_prerace_expanding.py` by hand.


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
| 2026 R06 Monaco | no track animation | OpenF1 has no car position after 13:09 UTC (six minutes in) for any car; the predictions are served |
| 2024: 6 races | some explanation packs | unchanged, see `docs/REPLAY_BACKFILL.md` |

### 2025 R06 Miami, added afterwards

Excluded until now: 35% of its FastF1 lap rows had no tyre data. OpenF1 could not simply replace it - its laps for that race stop after lap 1 and resume at lap 25 for every car - but its *stints* cover the whole race. `src/data-collector/repair_fastf1_tyres.py` keeps every FastF1 timing column and takes Stint, Compound and TyreLife from OpenF1's stints (session 10033). The two agree on the compound for 98.8% of the 649 laps both describe; FastF1's own tyre ages were 23-24 laps short in the first stint for every car that lost laps 1-24 (its count restarts where its data resumes), so OpenF1's replace them everywhere OpenF1 has a value. The repaired laps are `raw/v0.2-repairs/laps/2025_06.parquet` (raw/v0.2 is never written); the report beside them records the numbers.

Today's `process_inrace.py` reproduces every 2018-2025 row of `processed/v0.4` exactly from raw/v0.2 (only the race-control `rc_*` columns differ: v0.2 rows have never carried them and no model uses them), so Miami's 1,002 rows were appended to `processed/v0.2` in that same layout and v0.4 rebuilt with `merge_processed.py`; every other race is unchanged. The three in-race models scored it with `scripts/backtest_one_race.py` (the released configuration and backtest.py's own loop, narrowed to one race; checked by reproducing the served 2025 R05 LightGBM predictions to 1e-18) and it was appended with `publish_backtest.py --only-new --keep-metrics`.

Its explanation packs reproduced all 1,002 published probabilities for each model. Its replay track uses OpenF1's car positions (complete) with FastF1's lap timing (`build_replay_track.py --fastf1-laps`): FastF1 only has seconds since the session started, so the offset to wall-clock time is taken from the 539 laps both sources share, which agree on it within 0.38 s.

Races after Miami keep the forecasts and explanations they were published with, which were fitted without it. A refit of any of them now would include Miami - one race in ~190 - so it would differ slightly from what is served, the same situation as the conditional logit's optimiser noise above. The published 2025-2026 metrics are those of the 46-race run; Miami is listed under `added` in each manifest.
