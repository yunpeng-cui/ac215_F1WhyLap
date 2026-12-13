# WhyLap frontend data contract

The React app consumes only the read-only HTTP API. It never imports Parquet, model files, GCS clients, or raw training columns.

## Race and model identity

- raceId: YYYY_RR, with a zero-padded round.
- Pre-race model IDs: original (default) and expanded (experimental).
- In-race model ID: inrace-logreg-v0.2.
- Driver joins use driverId; three-letter code is display text only.

## Endpoints

| Endpoint | Purpose | Outcome/future boundary |
|---|---|---|
| GET /api/races | Union catalog and capability flags | Navigation metadata only |
| GET /api/models?task=... | Model registry | No predictions |
| GET /api/races/{raceId}/prerace?model_id=... | Historical pre-race prediction rows | Does not contain final result |
| GET /api/races/{raceId}/results?context=historical-analysis | Explicit historical outcome request | Called only after the actual-results switch |
| GET /api/races/{raceId}/laps | Available lap numbers | No future track state or outcome |
| GET /api/races/{raceId}/laps/{lap} | One allowlisted timing/probability snapshot | No target or final-result fields |
| GET /api/races/{raceId}/laps/{lap}/dynamics | Next-lap forecasts issued at `lap` (lap time s, gap to leader s, gap to the car ahead s with 80% range when validated, pit-entry probability, confident closing/opening trend) and `checked`: the forecasts issued at `lap-1` with their realised values | Forecasts for `lap+1` never carry realised values; realised values only for laps ≤ `lap`. Stored predictions from `data/artifacts/dynamics-lgbm-v0.1`, each season forecast by a model trained on earlier seasons; status `retrospective-lap-aligned` (replay only, not live). Races without the artifact: 404 and `capabilities.dynamics = false` |
| GET /api/races/{raceId}/drivers/{driverId}/probs?through_lap=N | One driver's revealed probability history | through_lap is required; rows are <= N |
| GET /api/races/{raceId}/explanation?lap=N&driver_id=...&model_id=... | Why one driver's win probability is what it is at lap N: `plain` sentences, SHAP `factors`, the `shap` summary, and the technical `lines` | Built from laps N-1 and N only |
| GET /api/evaluation?... | Aggregate exported metrics | No race outcomes enter replay state |
| GET /api/agent/status | Whether the Race Agent is configured, its model and tool names | No predictions |
| POST /api/agent/query | Race Agent answer plus the steps it took | Tools call the endpoints above; replay tools keep their allowlists |

## Race Agent

Request: `{question, context?: {raceId, raceName, lap, driverId, preRaceModelId, inRaceModelId, mode, mlFamiliarity}, history?: [{role, content}]}` (question up to 1000 characters, up to 12 history turns).

Response: `{answer, steps, model, usage, durationMs}`. Each step has `kind` (context, llm, tool, answer), `title` and `summary`; tool steps add `endpoint`, `args`, `status`, `durationMs` and a truncated `preview` of the data returned. The frontend shows these as the working flow.

The agent (DeepSeek, OpenAI-compatible tool calling) can only call the read-only endpoints in the table above plus `src/api-service/agent_knowledge.md` for engineering questions. `get_race_results` is the only tool that reveals outcomes, and the agent is told not to use it during a replay unless the user asks. Errors: 503 when `DEEPSEEK_API_KEY` is not set, 502 when DeepSeek fails, 429 above 20 questions per minute.

For any "why" question the agent calls `get_driver_explanation` (the explanation endpoint, gated at the viewer's lap like the snapshot tools) or reads the explanations in `get_live_snapshot`, and answers from the SHAP factors. `mlFamiliarity` is `new` (default) or `familiar`, from Settings; with `new` the agent avoids technical terms and calls the models Simple / Complex / More complex.

## Explanations (SHAP)

`GET /api/races/{raceId}/explanation` returns, besides the technical `lines`:

- `plain`: two to five short, direct sentences for a general viewer: the change (`Sainz: 26.5% → 30.9% chance to win (+4.4 pts).`), the main reason, what helped and what held the driver back in on-track terms (`Helped by moving up from P2 to P1 (+14.6 pts).`), what is on the timing screen now, and the biggest rival with both cars' numbers (`Sainz is ahead on the road (P1 vs P3)`).
- `factors`: `[{factor, label, points}]`, the driver's part of the change split over seven factors (place on track & gaps to other cars, recent lap times, tyre age & pit stops, safety car / flags, laps left, starting spot & team form, weather & track temperature; `other` only for older packs). Points are fractions of probability and add up to the driver's part.
- `bars`: what the Why panel draws: the `factors` (`kind: own`) plus the other cars (`kind: field`: the two rivals who moved this driver most, e.g. `Verstappen's chances fell`, and the `rest of the field`). They add up exactly to the change in the first sentence.
- `shap`: the summary they come from (`probability`, `change`, `driver`, `field.rivals`, `versus` = factor split of the gap to the main rival, `method`).

Live snapshots carry the same `plain` and `factors` next to each model's `lines`.

The race catalog's `capabilities.explainedModels` lists which models have a pack for that race (six 2024 races: `["lightgbm"]` only). The page requests explanations for those models only, and shows another model's explanation, labelled, when the selected one has none.

## Pre-race driver DTO

driverId, code, team, grid, predictedFinish, winProbability, and podiumProbability; plus `shap` when `<PRERACE_MODEL_VERSION>/shap.parquet` is installed: `{referenceProbability, factors: [{feature, label, points}], plain}`, exact SHAP values of the win probability against an average entry (reference + sum of points = winProbability).

predictedFinish is a continuous score and remains a decimal. Probability values are not normalized in the browser: for `condlogit`, `lightgbm` and `ensemble` (prerace-v0.4 onwards) they already sum to 1 (win) and 3 (podium) per race; for `original` and `expanded` they are driver-level marginals. The model list and default come from `GET /api/models?task=preRace`.

## Pre-race scores (outcome-revealing)

`GET /api/races/{raceId}/prerace/scores?context=historical-analysis` (same guard as `/results`): `{raceId, split, trainRaces, models: {id: score}, baselines: {grid, historical_grid}, seasonAverage: {id: average}, periodAverage: {id: average}}`. A score is `{drivers, win_brier, podium_brier, winner_log_loss, winner_probability, winner_rank, top_pick_won, podium_hits, position_mae, spearman}`. 503 when the installed pre-race version has no `race_metrics.parquet`, 404 for a race without a forecast. The Pre-Race page shows it under "Show actual results".

## Replay driver DTO

driverId, code, team, position, gapToLeader, compound, tyreLife, stops, raceProgress, winProbability, and podiumProbability.

The API constructs this DTO with an allowlist. Fields such as won, target podium, FinishPosition, actual, finalPosition, winner, retirementLap, labels, and future events are never serialized.

## Missing data

Null values stay null. The frontend renders Unavailable, UNKNOWN, or an em dash; it never converts missing predictions to zero. An unavailable real API never falls back to mock data.

## Installed artifacts

The API serves data/artifacts/<PRERACE_MODEL_VERSION>/ (features_and_predictions.parquet, metrics.json) and data/artifacts/<INRACE_MODEL_VERSION>/ (predictions.parquet, metrics.json), restored with `make data-pull` or written by `make publish`; each folder has a manifest.json with file hashes. Replay endpoints expose only the requested lap or history through the requested lap; final outcome columns are never returned.
