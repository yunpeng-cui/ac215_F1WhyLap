# Protocol: in-race advanced study (exploratory round, 2026-12-09)

This is a **new exploratory development round**, not the pre-registered confirmatory study of
`research/f1-sequence-model`. That study's frozen record and its "no-go" are kept unchanged. 2024
has been viewed many times and is **validation**, not an untouched test. 2025–2026 stay sealed; no
run in this folder opens them (`test_seasons_opened: []` in every manifest).

## Data and semantics

- Input: dev copy of processed v0.4 restricted to 2018–2024 (see AUDIT.md). Lap-aligned
  retrospective snapshots: "end of lap N for every running car". Not wall-clock as-of.
- One audited allowlist for all models (`wla/config.py`): 25 numeric current-state columns
  (positions, gaps, pace, carried-forward LapTimeRel/LapTimeSec, tyre/stop state, progress, track
  status, weather now, pre-race strength, field size), compound one-hot, missing indicators, and
  DriverId/TeamId/EventName embeddings (neural models only; maps fitted on training, unknown = 0).
  Never inputs: won, podium, top10, FinishPosition, Status, ClassifiedPosition, PitLaneTime, any
  future lap value.
- History windows: same driver-race only, exact consecutive laps, padding mask.

## Splits

| name | test races | training |
|---|---|---|
| `dev2023` | 2023 R12–R22 (11 races) | all races before 2023 R12 |
| `val2024` | 2024 in four blocks R1–6, R7–12, R13–18, R19–24 (all 24 races) | all races before the block |

Expanding window by blocks of six races (instead of a refit per race) is a compute compromise for a
CPU-only machine; every prediction still uses only strictly earlier races. Inside each fold the last
8 training races are the inner validation (early stopping, ridge/alpha choice, temperature/Platt
calibration); scalers, imputers, category maps and target standardisation are fitted on the inner
training races only.

## Selection rules (written before the val2024 runs)

- Configs are chosen on `dev2023` only: at most 4 configs per neural family (handoff cap 8),
  seed 17, criterion = dev race-weighted Brier (A) / mean standardised MAE over targets (B).
- val2024 reports two comparisons: (i) **same-input architecture comparison** with one common
  config (lookback 10, hidden 64, 1 layer, dropout 0.1, AdamW 1e-3, cap 50 epochs, patience 7);
  (ii) **per-family selected config** from dev2023. Seeds 17/42/2026 for neural models.
- Baselines in the same folds: Track A — leader rule, conditional logit, LightGBM current (no
  identity features, as the production trees), LightGBM exact lags (5), flatten-history MLP.
  Track B — persistence, constant trend, ARX.
- No model is declared better from the dev fold or from one block. Paired comparisons use per-race
  differences on identical keys and a 5,000-draw bootstrap over races. Many comparisons are made;
  CIs are reported unadjusted and labelled exploratory.

## Track A

Winner: masked softmax per snapshot, snapshot categorical cross-entropy, snapshot batches.
Podium: independent sigmoid per driver with BCE (separate training run; the probabilities are
**not** constrained to sum to 3 and are not renormalised). Primary metric: race-weighted Brier
(snapshot mean → race mean → mean over races). Also row-pooled Brier, categorical log loss, top
pick, phase Brier, ECE, calibration tables.

## Track B

Targets (delta form, each separately; units in `wla/config.py`): LapTimeRel (conditional on the
target lap being clean), LapTimeSec, PaceRel3, GapToLeader, GapPairFixed (gap to the car ahead at
t, measured at t+h), GapToAhead (diagnostic: the car ahead can change). Events (h = 1): pit entry
next lap among cars not pitting now; position class lose/same/gain (rank change ≠ on-track
overtake: pits, retirements and penalties are mixed in — "position-change forecast"). Position
delta regression is diagnostic only. Horizons: H = 1 first (all families, 3 seeds for neural);
then direct H = 3 and H = 5 models. Metrics: MAE/RMSE, skill vs persistence and trend, coverage,
by regime of the target window (green / pit / neutral — reporting only, never an input or filter
of the headline number) and race phase.
