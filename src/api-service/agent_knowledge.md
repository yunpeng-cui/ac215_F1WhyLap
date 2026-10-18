# WhyLap project knowledge for the Race Agent

Each `## section` is returned by the agent tool `get_project_docs(section)`.
Keep facts here in sync with the code, `data/artifacts/*/metrics.json` and `docs/`.
Numbers that change with a model version should be read from the evaluation tool, not copied here.

## overview
WhyLap is an AC215 project (Kyle Wang, Leo Li, Sia Sheng, Yunpeng Cui) that explains who is likely to win a
Formula 1 race and why, before the race and lap by lap during it.
- Pre-Race: forecasts each driver's finishing position, win probability and podium probability from
  information known before lights out (grid, qualifying, recent form).
- Race Replay: replays 170 historical races (2018-2025) lap by lap with the in-race model's win and podium
  probability for every driver after every completed lap.
- Race Agent: answers questions by calling the same read-only API the app uses, and shows each step.
All predictions are historical exports (frozen model artifacts). There is no live race feed yet.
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
Owner: Leo Li. Version prerace-v0.2. Two variants:
- original (default): features GridPosition, QualiPosition, DriverForm3 (average finish of the driver's previous
  3 races this season).
- expanded (experiment): original plus QualiGapPct, DriverPodiumRate3, TeamForm3, PitLaneStart, PriorRaceCount,
  QualiPositionMissing, Q1Missing.
Each variant has two scikit-learn pipelines (median imputation, standard scaling): a linear regression for the
finishing position and a multinomial logistic regression over {win, other podium, no podium}; win probability
is P(win) and podium probability is P(win) + P(other podium).
Protocol: fit only on 2018-2022, validate on 2023, test the frozen models on 2024-2025 (48 races).
Driver and team histories use only earlier completed races and reset every season. No test-based model selection.
Baselines: grid order, and historical win/podium rates per grid slot (training years only, Beta(1,1) prior).

## inrace-model
Owner: Kyle Wang. Version inrace-logreg-v0.2, data version v0.2.
One row = one driver at the end of one completed lap ("lap snapshot"). Labels: won (official finish = 1) and
podium (official finish <= 3).
Model: two logistic regressions (win, podium) in scikit-learn pipelines: median imputation and scaling for
numbers, one-hot encoding for the tyre compound. After prediction, probabilities are normalized within each lap
snapshot so win probabilities add up to 1 and podium probabilities add up to 3 (no driver above 100%).
Split: chronological by race; 124 training races (2018 round 1 - 2024 round 1) and 46 held-out test races
(2024 round 2 - 2025 round 24). All laps of a race stay on the same side. No validation split was exported.
Baselines: "the current leader wins" and "the current top three finish on the podium".
Known limits: the model is linear, so in the last quarter of a race it is less confident than the simple
leader baseline; win probabilities around 10-30% are too high and above 50% too low (calibration).
Planned next version: gradient boosted trees (LightGBM) with calibration and SHAP attributions per lap.

## inrace-features
23 features, all known at the end of the lap (no future information):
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

## evaluation
Metrics used across the app:
- Brier score: mean squared difference between a probability and the 0/1 outcome; lower is better.
- Winner pick accuracy: share of races (pre-race) or lap snapshots (in-race) where the driver with the highest
  win probability actually won.
- Podium overlap / top-3 hit rate: share of the real podium found among the three most likely drivers.
- AUC: ranking quality, 1 is perfect. MAE / RMSE / R2: finishing position error (pre-race only).
In-race results are reported by race stage (0-25%, 25-50%, 50-75%, 75-100% of the distance) because late laps
are much easier to predict. Use the get_model_evaluation tool for the exact current numbers.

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
