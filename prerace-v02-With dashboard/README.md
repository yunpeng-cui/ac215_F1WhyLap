# OCT25 pre-race dashboard and models — v0.2 data

Open index.html in your browser. dashboard-data.js is a local asset, so it works without an API or internet. Keep the files in this folder together. To serve locally: python3 -m http.server 8765 --bind 127.0.0.1, then visit http://127.0.0.1:8765. No hosting or GitHub push is required.

## Reproduce

Install requirements.txt in Python 3.12. From this folder:

```bash
python train_models.py --input prerace_v02_clean.parquet --out .
python -m unittest discover -p test_features.py
```

The source cleaner is included. It expects the uploaded results/ and quali/ directories. Raw data were not modified. The cleaned input is included for reproducibility. The separate 2018 download was not appended because it overlaps with the v0.2 races already present.

## Data and targets

3,435 driver–race observations, 172 races, 2018–2025. One observation = one driver in one race. Three entries without finish/grid were excluded. Missing raw race: 2018 round 14. Targets are actual finishing position and three finish categories (winner, other podium, outside podium). Disqualified drivers' official positions remain part of the target. DNFs with an official numeric finish are retained; DNF probability is not modeled.

Ten predictors: GridPosition, QualiPosition, DriverForm3, QualiGapPct, DriverPodiumRate3, TeamForm3, PitLaneStart, PriorRaceCount, QualiPositionMissing, Q1Missing. DriverId/TeamId identify historical groups but are not predictors. Histories reset each season and use previous three available races. Missing 2018 round 14 means that history uses available observations rather than inventing the absent result. Current race results never enter current race features.

Q1 gaps are percentages relative to the fastest valid Q1 time in the race, without mixing Q1/Q2/Q3. No cap or outcome-derived trimming was applied. Missing gaps remain NaN for training-only median imputation. 24 qualifying ranks fall back to grid with a flag; 43 pit-lane starts map to field size and retain a flag. First appearances use grid as DriverForm3, zero podium rate, count zero, and NaN team form. Season resets can make early-season forecasts rely heavily on grid and qualifying.

Q1 information is missing for entire races at 2022 R16 and 2025 R6. 2021 R12 (Belgium) remains included and is flagged UnusualRace in the full export; it is not a predictor. In-race exclusions caused by missing tyre data were not inherited. Raw records are historical official records; without publication-time logs, pre-start availability of every adjudicated grid/qualifying value cannot be independently proved.

## Evaluation protocol

Frozen estimators fit only 2018–2022 (102 races / 2,038 rows). Validation: 2023 (22 races / 439 rows). Test: 2024–2025 (48 races / 958 rows). No feature deletion, hyperparameter tuning, or calibration based on test results was performed. Earlier completed validation/test outcomes may update historical features for subsequent races, but estimators remain frozen. The first six races of 2024 were previously explored in an earlier prototype; disclose this when describing test independence.

Methods: grid order, historical grid rates, original three-feature linear/logistic regression, expanded ten-input linear/logistic regression. Original features are grid, qualifying rank, and prior driver form. Both learned position models are median imputation + scaling + linear regression. Both probability models are median imputation + scaling + three-category logistic regression (C=1, max_iter=3000). Win probability is the first category; podium sums the first two. Marginals are not race-normalized, independently calibrated, or jointly constrained to an exact winner/podium count.

Historical grid baseline: training-only average finish and win/podium frequencies for each starting grid, with Beta(1,1) smoothing for probabilities. Unseen grids fall back to training-wide estimates. Sorting probability scores gives winner/podium picks; position MAE/RMSE/R² evaluates linear scores. Ties use stable DriverId ordering. Brier scores average driver-level errors; winner and podium selections average races. No race-cluster uncertainty intervals are estimated.

## Interpretation

On the final test split, expanded MAE=3.1475, original MAE=3.1212, grid MAE=3.1190. Expanded win Brier=0.03210 versus original=0.03212 and historical grid=0.03153. Expanded podium Brier=0.07165 versus original=0.06369. Winner picks: expanded 26/48, original 28/48, grid 27/48. Expanded podium overlap=71.53%, original=70.14%, grid=70.83%.

Added features improved validation metrics but did not reliably improve the later test period. Keep the expanded implementation as an experiment, not a proven superior replacement. Lower RMSE than grid means fewer large squared errors even though MAE is slightly worse. Better probability scores than deterministic grid do not by themselves establish good calibration; inspect the calibration plots and historical-rate comparison.

## Files and handoff

- index.html + dashboard-data.js: interactive board and offline data.
- train_models.py / test_features.py: algorithm and historical-feature tests.
- models.joblib: original and expanded pipelines, each with position/events/features keys. Load trusted artifacts only, with matching runtime versions.
- features_and_predictions.csv / .parquet: full features, outcomes, split labels and prediction columns.
- metrics.json: metrics by split/season, calibration bins, training feature correlations, runtime and checks.
- historical_grid_rates.csv: training-only empirical reference.
- prerace_v02_clean.parquet, clean_prerace_v02.py, cleaning_report.json: reproducible cleaned input and cleaning decisions.

Dashboard users can select validation/test metrics, outcome calibration, season, round, and original/expanded models. Actual outcomes are hidden by default but remain in the local dataset. Training-race predictions are clearly identified as in-sample; do not use them to claim generalization. Future-race prediction requires building the historical features for entrants with unknown finish; engineer() currently operates on historical completed-race records.

Checks passed: feature-window arithmetic, season resets, row-order independence, no current-outcome leakage, unique keys, probability bounds/order, training-only median values, saved-artifact prediction reproduction, and dashboard filters. Logistic optimization completed in 24/38 iterations. SciPy emits an unused iprint option warning with this sklearn version; no convergence warnings were raised. This is a research dashboard, not a deployed API.
