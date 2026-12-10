# WhyLap project knowledge for the Race Agent

Each `## section` is returned by the agent tool `get_project_docs(section)`.
Keep facts here in sync with the code, `data/artifacts/*/metrics.json` and `docs/`.
Numbers that change with a model version should be read from the evaluation tool, not copied here.

## overview
WhyLap is an AC215 project (Kyle Wang, Leo Li, Sia Sheng, Yunpeng Cui) that explains who is likely to win a
Formula 1 race and why, before the race and lap by lap during it.
- Pre-Race: forecasts each driver's finishing position, win probability and podium probability from
  information known before lights out (grid, qualifying, recent form).
- Race Replay: compares three v0.4 in-race candidates lap by lap on the 2024 expanding-window validation races.
- Live and Simulated Live: the live path consumes incremental snapshots; Simulated Live exercises the same UI
  and spoiler gate using completed historical races with track artifacts.
- Race Agent: answers questions by calling the same read-only API the app uses, and shows each step.
Historical pages use frozen exports. The live runner is implemented, but it is only active while a supported
race session is being collected; otherwise the Live page explicitly reports that no session is connected.
Predictions are for fan analysis, not betting advice. Probabilities describe the model's belief, not causes.

## architecture
Five containers, run in order by `docker compose up --build` (or `make run`):
collector (FastF1 download) -> processor (cleaning, feature tables) -> trainer (models) -> api (FastAPI) -> frontend (React + Vite).
The public demo is one Cloud Run container that bundles the React build, the FastAPI service and the frozen
artifacts, behind HTTP Basic authentication. Merging to `main` triggers Cloud Build: restore DVC artifacts from
GCS -> run API tests -> build the Docker image -> push to Artifact Registry -> deploy to Cloud Run.
The Race Agent flow: frontend -> POST /api/agent/query -> FastAPI gateway -> agent service (DeepSeek LLM with
tool calling) -> the existing read-only race data endpoints -> grounded answer plus the list of steps taken.

## data
Source: the FastF1 Python library (official F1 timing data), 2018-2025 seasons.
- raw v0.2: 172 of 173 races downloaded (2018 round 14 failed to load). Tables per race: results, quali, laps,
  weather, track_status, race_control, event (scheduled race distance).
- The collector runs from a laptop because F1's timing server blocks cloud machines. It respects FastF1's
  500 calls/hour limit by waiting, and resumes from the last saved race.
- In-race cleaning (process_inrace.py), each race checked on its own:
  drops FastF1's generated rows for the lap a car retired on; rebuilds positions from line-crossing order when
  FastF1's are missing or duplicated; decodes track status codes into safety car / VSC / red / yellow flags;
  maps 2018 tyre names (hypersoft, ultrasoft, ...) onto soft/medium/hard per race; does not count red-flag tyre
  changes as pit stops; caps gaps at 180 s; fills missing tyre life within a stint.
- Races excluded from in-race data: 2021 round 12 (Belgium, only 3 laps run, all behind the safety car)
  and 2025 round 6 (35% of lap rows have no tyre data). 170 races and 187,139 driver-lap rows remain.
- Pre-race data: 3,435 driver-race rows from 172 races; 3 entries excluded; pit-lane starts placed at the back.

## prerace-model
Version prerace-v0.5 (built 2026-12-09). Every race from 2018 to 2026 (196 races) has a forecast made by
models refitted before that race on every earlier race (expanding window; 2017 is a warm-up season used only
for training). Five models:
- ensemble (default): the average of the conditional logit and LightGBM.
- condlogit: one softmax over the race's drivers on 12 pre-race inputs (grid, qualifying position and gap,
  gap to teammate, team's qualifying pace, pit-lane start, recent and longer-run form, podium and DNF rates,
  team form). Win chances add up to 100% and podium chances to 3 places.
- lightgbm: gradient-boosted trees on the same 12 inputs, normalised within the race.
- original: grid, qualifying position and recent form; 3-class logistic regression (the v0.2 model).
- expanded: the original plus seven inputs (the v0.2 expanded model).
Before every race the conditional logit and LightGBM are calibrated on their own earlier forecasts (a
temperature: the conditional logit was too cautious and is sharpened, by about 1.7). Settings were chosen on
2018-2024 (validation); 2025-2026 is the test period. Calibration is what v0.5 adds over v0.4, and it helped
on both periods: ensemble win Brier 0.0305 -> 0.0297 on validation and 0.0274 -> 0.0259 on test (better in 31
of 47 test races), winner log loss 1.14 -> 1.03 on test. Resetting team or driver history at regulation
changes (2022, 2026) and weighting recent races more were tried and did not help on validation.
A neural conditional logit (the conditional logit plus a small hidden layer) was also tried: with enough
regularisation it reduces to the conditional logit, with less it overfits; it was not adopted.
On 2025-2026 the ensemble (0.0259) is ahead of the original model (0.0277) and the grid-slot baseline (0.0270)
but not by a margin that holds race by race.
After a race, /api/races/{id}/prerace/scores gives each model's win and podium Brier, the winner's
probability and rank, podium picks and finish error for that race, with season averages.
Baselines: grid order, and historical win/podium rates per grid slot (earlier races only, Beta(1,1) prior).

## inrace-model
Current release: data/model version v0.4, feature families F0+F1, with three candidates:
- Conditional logit: within-lap softmax; L2 = 1e-5. Coefficient decomposition is exact.
- LightGBM: 100 estimators, 31 leaves, min_child_samples = 1120, reg_lambda = 1.0. Explanations use TreeSHAP.
- EBM: 10 interactions, 1 outer bag, learning rate 0.1, 200 maximum rounds, 64 bins and 20-round early stopping.
  Its additive shape-function decomposition is exact by construction.
Win probabilities are normalized to sum to one within each completed-lap snapshot; podium probabilities sum
to three and are clipped at one.
Protocol: expanding-window validation over 24 races in 2024. Before every validation race the model is refit
using strictly earlier races only; all laps from a race stay together. The candidates use uniform weighting and
are retrained every race. Use get_model_evaluation with the full model id and split=validation for exact metrics;
do not quote the archived v0.2 result as evidence for a v0.4 candidate.
The archived `inrace-logreg-v0.2` remains installed for broad historical coverage but is not one of the three
release candidates shown in the current model switch.

## inrace-features
The release F0+F1 path has 37 exported columns, all known at the end of the lap. The original F0 features are:
- Position: position at the end of the lap.
- GapToLeader, GapToAhead, GapToBehind: seconds, from line-crossing times of the same lap number, capped at 180 s.
- PaceRel3: mean of the last 3 clean laps, each divided by the field median of that lap (<1 means faster than
  the field). Clean laps exclude lap 1, in/out laps and safety car / VSC / red flag laps.
- Compound (soft, medium, hard, intermediate, wet, unknown), TyreLife (laps on this set).
- Stops (pit stops so far, red-flag tyre changes excluded), OwesStop (dry race and fewer than two different dry
  compounds used, so at least one stop is still owed), PitThisLap, OutLap.
- LapsRemaining and RaceProgress, from the scheduled race distance.
- is_sc, is_vsc, is_red, is_yellow: track status during the leader's lap.
- TrackTemp, Rainfall: latest weather reading before the end of the lap.
- GridPosition, PitLaneStart, QualiGapPct (Q1 gap to the fastest Q1 lap, %, capped at 7), TeamForm3 (team's
  average finish over its previous 3 races this season).
Strongest effects (standardized coefficients): Position and GapToLeader by far, then GapToAhead, GridPosition,
TeamForm3, OwesStop and PaceRel3. Safety car and weather features have small effects.
F1 adds neutralisation state and recovery, measured pit cost, laps since pit, field strategy counts, tyre-age
comparisons and local traffic density. Driver/team identity features are excluded because they degraded held-out
performance despite containing real but sparse signal.

## evaluation
Metrics used across the app:
- Brier score: mean squared difference between a probability and the 0/1 outcome; lower is better.
- Winner pick accuracy: share of races (pre-race) or lap snapshots (in-race) where the driver with the highest
  win probability actually won.
- Podium overlap / top-3 hit rate: share of the real podium found among the three most likely drivers.
- AUC: ranking quality, 1 is perfect. MAE / RMSE / R2: finishing position error (pre-race only).
In-race results are reported by race stage (0-25%, 25-50%, 50-75%, 75-100% of the distance) because late laps
are much easier to predict. Use the get_model_evaluation tool for the exact current numbers.

## explainability
Every probability the app shows can be explained with SHAP, and the agent answers "why" questions from it.

In-race (replay and live): for one driver at one lap, the change in win probability since the previous lap
splits exactly into this driver's part and the rest of the field's part (a two-player Shapley value on the
normalised probability). The driver's part is then divided over every model input by its SHAP value of the
model score - TreeSHAP for LightGBM; for the conditional logit and the EBM the SHAP values are exact and come
straight from the coefficients and shape functions - and the inputs are summed into seven factors a viewer
recognises: place on track & gaps to other cars, recent lap times, tyre age & pit stops, safety car /
flags, laps left, starting spot & team form, weather & track temperature. The sentences name what
actually happened on track for each factor (moving up from P2 to P1, tyres a lap older) when that
agrees with the direction of the effect, and otherwise quote the car's numbers. Against the main rival, the same factors split the gap
between the two cars' scores. The plain sentences say which factors pushed the probability up or down and by
how many percentage points, which rival moved it, and who the main threat is. Answers state the numbers directly ("Sainz's win chance rose from 26.5% to 30.9%") and never say what
"the model thinks" or "predicts"; the factors are associations, not causes of anything on track.

Pre-race: exact SHAP values of each driver's win probability, computed over every coalition of inputs (at
most 2^10), against an average entry. They add up exactly to the probability in the table; qualifying
position and grid slot carry most of it (mean 2.5 and 1.4 points per driver).

Checks: the factors add back up to the driver's part for all three models (tests), the regenerated packs
reproduce every published probability to 1e-6 or are refused, and the pre-race values rebuild the published
probabilities to 1e-16. The EBM packs could not be regenerated on a second machine (its refit is not
bit-for-bit reproducible across platforms), so the EBM's plain explanation is summarised from the five
largest inputs each older pack kept, plus "other inputs".

## versioning
Every pipeline path is versioned (raw/v0.2, processed/v0.2, models/inrace-logreg-v0.2); shared versions are
never overwritten, a change gets a new version. Large frozen Parquet exports are tracked with DVC: Git stores
small .dvc pointer files with the content hash, the files live in gs://ac215-f1whylap-data/dvc. `dvc pull`
restores the exact files; Cloud Build runs the same pull, so every deployment uses the hashes committed in Git.

## deployment
Google Cloud Run service `whylap-demo` in us-east1: one container, scales to zero when idle, at most one instance
to control cost. Secrets (demo password hash, DeepSeek API key) are configured on the service, never in Git.
The team has a 50 USD cloud credit budget; Cloud Run with scale-to-zero costs almost nothing when idle.

## limitations
- Historical analysis only; no live timing connection yet.
- Public timing data has no fuel load, tyre wear or energy deployment; tyre life is laps on a set, not wear.
- Few wet races, so wet-weather predictions are less reliable.
- Probabilities are model beliefs; a change in probability is not a causal explanation.
- The replay probability history only covers completed laps; lap 0 (pre-race) comes from the pre-race model.
