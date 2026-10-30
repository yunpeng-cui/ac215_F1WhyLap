# Frozen protocol and leakage audit

## Split and selection

- Training pool: races strictly before the race being predicted, at most 2018–2023 for the first
  2024 fold. The split is applied before history windows or next-state targets are produced.
- Validation: the 24 races in 2024. Three time-spaced races (R1/R12/R24) are used only as an
  engineering screen. Any architecture or hyperparameter chosen from that screen is selection
  on validation and is not an unbiased final estimate.
- Sealed test: 2025–2026. `load_history` passes `filters=[("Season", "<=", season)]` to the
  Parquet reader, so sealed rows are never materialised; `build_windows` refuses any frame that
  still contains a sealed season. `test_seasons_opened: []` is recorded only for runs made with
  this loader (the first screen, made before pushdown, is marked superseded).
- Development (allowed before the screen): pre-validation 2023 folds only (R8, R16). They were
  used for exactly one decision: Adam (lr 0.003) instead of SGD, because SGD under-fitted the
  winner objective on both folds (scratch 0.0062/0.0045 vs 0.0050/0.0010 race-weighted Brier).

## Information availability

- Scalers and next-state target scaling are fit on prior races only, separately per fold.
- Windows stay inside `(Season, Round, DriverId)` and never cross races or drivers.
- A next-lap target exists only when the same driver has exactly `LapNumber + 1`.
- Missing history and missing state values have explicit masks.
- No finish position, final status, `won`, `podium`, or future event is an input.
- Current field context is permutation-invariant. Driver order is not a semantic token order.
- A car that has disappeared is absent from the current masked softmax. This matches the current
  repository protocol but means retirement availability must be defined before live serving.

## Snapshot limitation

The processed table has no wall-clock timestamp. Equal-lap rows are completed at different
times (raw v0.2 audit: median within-lap completion spread 85 s, P95 215 s, max 4,775 s).
Therefore every number here is a **lap-aligned retrospective comparison** with the existing
baselines, not a wall-clock as-of (live-safe) evaluation. A deployable model needs an event-time
as-of builder (or an explicit end-of-lap watermark) and a new backtest using that builder.

## Variants compared in every fold

| Name | What it is |
|---|---|
| `scratch_winner` | shared encoder + winner head, winner loss only (λ = 0) |
| `pretrain_finetune` | next-state pretraining, then winner loss with encoder LR × 0.25 |
| `pretrain_smalllr` | same pretrained encoder, winner loss with encoder LR × 0.02 |
| `pretrain_frozen` | same pretrained encoder frozen; only the winner head is trained |
| `joint_multitask` | from scratch, `L_win + λ·L_next` on the same batches, one shared encoder |
| `history_lightgbm` | LightGBM on exactly the same history-window inputs |
| `history1_lightgbm` | the same LightGBM with history = 1 (controlled history ablation) |
| `condlogit`, `lightgbm`, `ebm` | deployment-comparable fixed F0+F1 trio (row-level artifacts) |
| `lightgbm_f2` | verified-best LightGBM F0+F1+F2 (row-level export) |
| `leader_rule` | P1 gets probability 1 |

λ is chosen inside every fold from {0.25, 1, 4} on the latest 8 races of that fold's own
training history (inner train = the earlier races; scaler refit on inner train). The criterion is
inner race-weighted win Brier. The evaluated race is never involved.

## Tasks and metrics

Winner prediction:

- primary: race-weighted win Brier (mean within snapshot, then race, then races);
- compatibility: row-pooled win Brier used by the historical leaderboard;
- early/middle/late Brier (row and race-weighted) and top-pick accuracy;
- paired per-race differences, candidate wins, and a 5,000-draw paired race bootstrap 95% CI for
  both race-weighted and row-pooled per-race Brier.

One-lap forecast, reported per target, never as one mixed-unit number:

- `GapToLeader`, `PaceRel3`: MAE and RMSE vs persistence and vs constant trend;
- `Position` delta: MAE and RMSE vs persistence, plus the share of rows that changed;
- `TyreLife`: MAE/RMSE vs persistence and vs +1-lap ageing;
- `StopIncrement`: precision/recall/AP vs the bookkeeping rule "PitThisLap = 1 now" (a stop
  count rises the lap after the in-lap, so this is not a forecast);
- `PitEntry`: among cars not pitting now, does the car pit on the next lap — precision, recall,
  average precision against the base rate.

Models are trained with squared error, which targets the conditional mean; MAE rewards the
median (zero for these deltas). Both are shown. These are forecasts of the next lap-aligned
state; they are not attributions or causal explanations of the winner probability and do not
promise an overtake at a particular place or lap. 3-lap rollouts and uncertainty coverage are
out of scope until one-lap forecasts beat persistence.

Podium is deferred.

## Pre-registered freeze rule (written before any 2024 score was seen)

1. The screen scores all variants on R1/R12/R24. It cannot declare a winner.
2. Exactly one primary sequence candidate is frozen: the neural variant with the lowest pooled
   race-weighted Brier over the three screen races. Its settings are not changed afterwards and
   λ stays the per-fold inner-validated rule above. No new grid is run.
3. The 24-fold run then reports every variant, with the primary candidate's comparisons as the
   pre-registered ones: vs `history_lightgbm`, vs the deployment trio and vs the verified-best
   trio. All other comparisons are secondary/exploratory. The three screen races are part of the
   24, so the primary candidate's 24-race estimate carries mild selection optimism.

## Go/no-go after the 24-fold run

- **Go to a compact causal TCN + permutation-equivariant set encoder (GRU as control)** only if
  the primary candidate beats `history_lightgbm` and each fixed baseline in a majority of the 24
  races, the paired race-weighted 95% CI lies entirely below zero, and its one-lap forecast beats
  persistence on pooled MAE and RMSE for GapToLeader and PaceRel3 with PitEntry AP above the base
  rate.
- **Keep self-supervised pretraining** only if a pretrain variant beats `scratch_winner` with a CI
  below zero and keeps its forecast skill after fine-tuning.
- **No-go** if `joint_multitask` and `scratch_winner` both remain clearly worse than
  `history_lightgbm` (it wins a majority of races, or the CI excludes zero in its favour):
  keep the tree models, do not build GRU/TCN, and keep sequence work only as an explicitly
  labelled forecast side-line.
- Whether causal history helps at all is read from `history_lightgbm` vs `history1_lightgbm`.
- 2025–2026 stay sealed regardless of the outcome until the project explicitly opens them.

## Freeze record (after the screen, before scoring the other 21 races)

Screen run `results/screen-2024-r01-r12-r24-v2` (W&B group `screen-2024-r01-r12-r24-v2`, suite
run `4t7v4f9u`). Neural race-weighted Brier over R1/R12/R24: joint_multitask 0.010225,
scratch_winner 0.010382, pretrain_finetune 0.012659, pretrain_smalllr 0.017618,
pretrain_frozen 0.024918. By the rule above the primary candidate is **`joint_multitask`**,
with λ per fold from {0.25, 1, 4} on the latest 8 training races, Adam lr 0.003, 8 epochs,
hidden 24, history 4, seed 17. Nothing else is changed for the 24-fold run; its folds were
fitted into the cache under the same fingerprint before this record and their scores were not
read.
