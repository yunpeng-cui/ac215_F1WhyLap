# Results (exploratory round 2026-12-09) — living document

All numbers are retrospective, lap-aligned and computed on 2024, which is **validation** (seen in
earlier work), not an untouched test. 2025–2026 were not opened. Sections marked **PENDING** have no
result yet; nothing is inferred for them.

Compute: tuning and validation ran on a RunPod RTX PRO 4500 pod (`umvbgk9mvoohtp`, $0.72/h, user
budget cap $7); W&B project `whylap-inrace-advanced` (runs published from the saved logs on the
laptop; the pod itself ran with W&B disabled so no credentials left the laptop).

## Track A — winner probability

### Tuning (dev2023, two blocks R1–R11 / R12–R22, 8 configs per family × 3 seeds)

Selected by the mean race-weighted Brier over the 6 dev jobs (`configs/outcome_selected_screen.json`).
Dev means of the selected configs: transformer 0.00658, mlp_current 0.00704, mlp_flat 0.00775,
gru 0.00796, gnn 0.00803, lstm 0.00854, condlogit 0.01042, lgbm_lag 0.01054, lgbm_current 0.01129,
leader 0.01524. On 2023 every neural family beat the trees.

### Validation 2024, six-race expanding blocks, selected configs, 3 seeds (`results/A-val2024-won-selected`)

| model | RW Brier (mean ± sd seeds) | vs production EBM: mean diff [95% race-bootstrap CI], races better |
|---|---|---|
| lgbm_lag (tuned) | **0.01763** ± 0.00019 | −0.00056 [−0.00311, +0.00192], 12/24 |
| production EBM F0+F1 | 0.01819 | — |
| production condlogit F0+F1 | 0.01853 | |
| lgbm_current (tuned) | 0.01923 ± 0.00054 | +0.00105 [−0.00186, +0.00391], 9/24 |
| production LightGBM F0+F1 | 0.01925 | |
| production logreg F0+F1 | 0.02036 | |
| LSTM | 0.02054 ± 0.00133 | +0.00235 [−0.00333, +0.00834], 11/24 |
| GRU | 0.02080 ± 0.00020 | +0.00261 [−0.00333, +0.00851], 11/24 |
| condlogit (ours) | 0.02086 ± 0.00026 | +0.00267 [−0.00051, +0.00618], 10/24 |
| Transformer | 0.02109 ± 0.00171 | +0.00290 [−0.00315, +0.00930], 9/24 |
| MLP flatten-history | 0.02165 ± 0.00141 | +0.00347 [−0.00156, +0.00861], 9/24 |
| MLP current | 0.02187 ± 0.00068 | +0.00368 [−0.00172, +0.00967], 9/24 |
| GNN | 0.02262 ± 0.00106 | +0.00444 [−0.00121, +0.00995], 8/24 |
| leader rule | 0.02698 | |

No model is significantly better than the production EBM; all neural families are worse on average.

### Why the complex models lost (checked, not assumed)

1. **Identity embeddings memorised 2023.** 2024 had 9 Verstappen wins and 15 by six other drivers.
   Seed-17 Brier on races VER won vs the rest (EBM on identical keys): transformer 0.0064 vs EBM
   0.0145 when VER won, 0.0304 vs 0.0204 otherwise; GRU 0.0071 / 0.0295; LSTM 0.0075 / 0.0314;
   GNN 0.0072 / 0.0304. In races VER did **not** win the neural models still gave him a mean win
   probability of 0.22–0.27, EBM 0.10, the trees 0.12. Models without identity inputs (condlogit,
   trees) do not show the pattern. This also explains why the same models won the 2023 dev screen
   (a Red Bull season). It is overfitting to identity, not a code error.
2. **Less training information than production.** Our folds hold out the latest 8 races for early
   stopping and calibration, and refit every 6 races; the production artifacts refit before every
   race on all earlier races (`train_races` 123…146). This handicaps every model here, trees included.
3. **Calibration** (temperature fitted on the 8 inner races) slightly hurt the neural models
   (uncalibrated is 0.0002–0.0007 better) and helped the trees; small next to 1–2.
4. Code checks that passed: winner softmax sums to 1 (max error 4e-7), identical test keys for every
   model, padding/permutation/causality tests (17 tests), no sealed rows, LightGBM uses no identities.

### Fair re-test (`results/A-val2024r-won-refit-all`)

Per-race expanding folds (24 folds, each race trained on all earlier races, like production), early
stop on the latest 8 training races, then **refit on all earlier races** for the early-stopped
epoch/tree count (no calibration step remains). Neural models with identity embeddings and without
(`noids`, separately tuned on dev2023 with the same 8-config × 2-fold × 3-seed grid). Trees and
baselines 3 seeds; neural seed 17 only (compute priority moved to Track B).

| model | RW Brier | vs EBM [95% CI], races better |
|---|---|---|
| production EBM | **0.01819** | — |
| production condlogit | 0.01853 | |
| lgbm_lag refit | 0.01859 ± 0.00016 | +0.00040 [−0.00198, +0.00270], 11/24 |
| MLP current, no ids | 0.01882 | +0.00063 [−0.00271, +0.00422], 9/24 |
| GRU, no ids | 0.01893 | +0.00075 [−0.00293, +0.00463], 11/24 |
| LSTM, no ids | 0.01919 | +0.00100, 11/24 |
| Transformer, no ids | 0.01939 | +0.00121, 12/24 |
| MLP flatten, no ids / GNN, no ids | 0.01947 / 0.01949 | +0.0013, 10–12/24 |
| lgbm_current refit | 0.01968 | +0.00149, 8/24 |
| GRU / Transformer with ids | 0.01996 / 0.02055 | +0.0018 / +0.0024 |
| MLP / GNN / LSTM with ids | 0.0218–0.0227 | +0.0036 to +0.0045 |

Removing identity embeddings improved **every** neural family on 2024 (e.g. LSTM 0.02267 → 0.01919,
GNN 0.02217 → 0.01949) while it made them worse on 2023 dev (e.g. transformer 0.0066 → 0.0097):
the identity hypothesis is confirmed in both directions. Without identities the neural models land
at the tree/EBM level, not above it. Per-race refit did not help the trees (0.01763 → 0.01859)
because the refit leaves no held-out races for the calibration step that had helped them.

**Track A conclusion.** Five real architectures (MLP current/flatten, LSTM, GRU, causal Transformer,
GNN) were implemented, tuned and validated; none beats the production EBM on 2024 under either
protocol, and every difference vs EBM has a 95% CI that includes zero. Complex ≠ better here: the
signal in lap-aligned state is mostly captured by current gaps/positions, and extra capacity
mainly memorised driver identity. Recommendation: keep the production EBM; do not ship a neural
outcome model.

### Other Track A runs

- Same-input common config (lookback 10, hidden 64, `results/A-val2024-won-common`, 3 seeds): GRU
  0.02026, LSTM 0.02029, MLP flatten 0.02048, condlogit 0.02103, Transformer 0.02109, GNN 0.02248
  (EBM 0.01819). Same ordering problem as the tuned runs.
- Podium (independent sigmoid head, `results/A-val2024-podium-selected`, 3 seeds, six-race blocks,
  with ids): production condlogit 0.04575, production LightGBM 0.04633, lgbm_current 0.04830,
  lgbm_lag 0.04837, logreg 0.05055, EBM 0.05077, Transformer 0.05292, GRU 0.05313. lgbm_lag vs EBM
  −0.0024 [−0.0091, +0.0031], 12/24. Podium probabilities are not constrained to sum to 3.
- Top 10: label audited (AUDIT.md) and available as `top10` in the dev copy; **not trained** (extension, pending).

## Track B — race dynamics

Validation 2024 (24 races, six-race expanding blocks, early stop on the latest 8 training races).
Tuning on dev2023 (two blocks): LSTM/GRU/TFT 8 configs × 2 seeds, LightGBM 8 configs; ARX ridge
alpha and Kalman noise chosen inside each fold on training data only. Neural rows are the mean of
seeds 17/42/2026 (H=1) or seed 17 (H=3/5). Cells: MAE (skill = 1 − MAE/MAE persistence, identical rows).
Reports: `results/B-val2024-h1-combined/summary.md`, `results/B-val2024-h35-combined/summary.md`.

### H = 1 (next lap)

| model | LapTimeRel | LapTimeSec (s) | PaceRel3 | GapToLeader (s) | GapPairFixed (s) | GapToAhead (s, diag.) |
|---|---|---|---|---|---|---|
| persistence MAE | 0.0055 | 3.935 | 0.0022 | 2.528 | 1.799 | 1.304 |
| constant trend | −0.639 | −0.784 | −0.213 | −0.072 | −0.256 | −0.505 |
| ARX (ridge, exact lags) | 0.075 | −0.337 | 0.120 | 0.183 | 0.065 | −0.082 |
| Kalman LLT + exog. | 0.089 | −0.732 | 0.052 | 0.173 | 0.060 | −0.055 |
| **LightGBM (tuned)** | **0.195** | **0.296** | **0.305** | **0.461** | **0.255** | **0.142** |
| LSTM | 0.136 | 0.211 | 0.243 | 0.340 | 0.149 | 0.006 |
| GRU | 0.130 | 0.209 | 0.241 | 0.335 | 0.132 | −0.011 |
| TFT | 0.137 | 0.198 | 0.246 | 0.324 | 0.129 | −0.022 |

Paired per-race tests (5,000 race bootstrap): LightGBM beats persistence in 24/24 races on all six
targets and beats ARX in 24/24 on all six (all CIs exclude 0). TFT is worse than LightGBM on every
target (CIs exclude 0; 0–2 of 24 races better). LSTM/GRU/TFT beat persistence on 5 targets but not on
GapToAhead. Untuned LightGBM is within 0.001 of tuned — the tree result is not a tuning artefact.

By regime of the target lap (LightGBM, H=1 skill): LapTimeSec green 0.396 (23,636 rows), pit 0.524
(1,287), SC/VSC/red **0.071** (993); GapToLeader green 0.463, pit 0.587, neutral 0.294; GapPairFixed
green 0.144, pit 0.507, neutral 0.137. Most of the pit/neutral gain is predictable bookkeeping of a
known in-lap/SC state; under neutral laps the model adds little. Linear ARX/Kalman break on LapTimeSec
because pit and SC laps are large discrete jumps (their negative skill comes from those rows).

### H = 3 and H = 5 (direct models, seed 17)

| model | H3 GapToLeader | H3 LapTimeSec | H3 GapPairFixed | H5 GapToLeader | H5 LapTimeSec | H5 GapPairFixed |
|---|---|---|---|---|---|---|
| persistence MAE | 6.271 | 5.938 | 4.312 | 9.253 | 6.689 | 6.278 |
| ARX | 0.139 | −0.278 | −0.001 | 0.199 | −0.187 | −0.004 |
| Kalman | 0.136 | −1.661 | 0.004 | 0.182 | −2.420 | −0.000 |
| **LightGBM** | **0.418** | **0.230** | **0.155** | **0.404** | **0.271** | **0.133** |
| LSTM | 0.292 | 0.101 | 0.040 | 0.298 | 0.105 | 0.031 |
| GRU | 0.301 | 0.100 | 0.050 | 0.296 | 0.124 | 0.035 |
| TFT | 0.311 | 0.069 | 0.017 | 0.259 | 0.067 | −0.010 |

The Kalman local-linear-trend extrapolates slope across pit/SC jumps in the raw-seconds series and
degrades sharply with horizon; it is a weak baseline here, as specified (latent pace is a model
quantity, not identified true pace).

### Events (H = 1)

| model | pit entry next lap: Brier (prevalence 0.0304 → 0.0295) | PR-AUC | position class lose/same/gain: log loss (prior 0.592) | Brier (prior 0.313) |
|---|---|---|---|---|
| logistic (lags) | 0.0294 | 0.103 | 0.482 | 0.261 |
| **LightGBM** | **0.0278** | **0.152** | **0.402** | **0.227** |
| LSTM | 0.0284 | 0.146 | 0.430 | 0.242 |
| GRU | 0.0282 | 0.145 | 0.421 | 0.237 |

Pit entry is weakly predictable (PR-AUC 0.15 vs a base rate of 0.03; precision ≈ recall ≈ 0.20 when
flagging as many laps as the base rate). The position class is a rank change, not an on-track overtake.

### Identity-embedding ablation in Track B (`results/B-val2024-h1-all`)

Separately tuned noids LSTM/GRU/TFT are within ±0.01 skill of the versions with identities on every
target (e.g. GapToLeader LSTM 0.340 → 0.342, TFT 0.324 → 0.333). Identity is not what limits the
networks in Track B; LightGBM stays clearly ahead. **Known defect:** the recurrent *event*
classifiers (`ev_lstm`, `ev_gru`) ignored the `use_ids` switch until it was fixed after the runs
(regression test added), so `ev_*:selected_noids` rows are **not** a valid no-identity ablation and
are excluded from conclusions (`ev_lstm` noids is bit-identical to its id run, which is how the bug
was found). One B dev noids job (TFT lookback5_hidden64, seed 42, fold 1) failed with CUDA OOM; that
config was excluded from the noids selection as incomplete.

### Inference artifact and replay (`artifacts/dyn-lgbm-h1-lt202419`, `results/replay-dyn-lgbm-h1-lt202419`)

LightGBM (tuned params), point (L1) + q0.1/q0.9 models per target, fitted on races before 2024 R19,
replayed lap by lap on 2024 R19–R24 with only rows ≤ as-of lap visible: 40,608 forecast records,
valid JSON, replay output identical to batch output (max abs diff 0.0), skill 0.20 / 0.45 / 0.29 /
0.46 / 0.26 / 0.15 (order as above), 80% interval coverage 0.80 / 0.84 / 0.79 / 0.82 / 0.79 / 0.79 →
all marked `interval_validated` (rule |coverage − 0.8| ≤ 0.05 on these replay races). Latency p50
≈ 120 ms per as-of lap for the whole field on the laptop CPU (includes feature building). Status is
`retrospective-lap-aligned`; it is **not** live-ready (no event-time as-of builder yet).

## Implementation status (handoff acceptance checklist)

- [x] Phase 0 audit, sealed-safe loader (dev copy + predicate + guards), historical deviations recorded (AUDIT.md).
- [x] Track A: MLP (current + flatten), LSTM, GRU, causal Transformer, GNN implemented, tuned (8 configs, 2 dev folds, 3 seeds), validated vs same-protocol baselines and production artifacts; winner (softmax) and podium (independent sigmoid); Top 10 label audited only.
- [x] Track B: persistence/trend/ARX, LightGBM, LSTM and GRU (separately), Kalman local linear trend, TFT (variable selection, static encoders, LSTM enc/dec, gating, interpretable attention) — all run at H=1, H=3, H=5; per-target baselines complete; event targets for logistic/LightGBM/LSTM/GRU.
- [x] Same chronological folds and identical test keys for every model; per-row predictions and per-race metrics saved under `results/*/predictions` (git-ignored, 1.5 GB; copy of the pod output in `whylap-data/research/inrace-advanced/pod-pulls/final`, sha256 c3c1214a…64e9).
- [x] Gains, losses and uncertainty reported with paired race-bootstrap CIs; 2024 is labelled validation; many comparisons, CIs unadjusted.
- [x] Track B inference artifact, schema, persistence fallback, stale flags, lap-by-lap replay with consistency check.
- [ ] Live readiness: **not claimed.** No event-time as-of builder; every score is lap-aligned retrospective.
- [x] README with Windows commands that were run.

## Limitations and next steps

1. 2024 is validation, already viewed; a confirmatory test needs the sealed 2025 season — to be opened only with your decision on a frozen config (proposal: Track B LightGBM H=1/3/5 artifact; Track A: none).
2. Track A neural refit runs used one seed; trees and baselines three.
3. Track B neural models were trained on inner-train races only (no full-history refit); LightGBM's lead (CI clear of 0 on every target) is large compared with what a refit could change, but it was not measured.
4. Lap-aligned snapshots use other cars' same-lap information (field median in LapTimeRel, gaps); a live version needs an event-time builder with arrival timestamps ≤ cutoff before any live claim.
5. Multi-task (A+B) and recursive multi-step rollouts were not run (handoff Phase 7 extension).
6. Frontend integration was not done: only validated targets with validated intervals should be shown; the artifact meta records which intervals passed.

## Track B — confirmatory test on 2025 (`results/B-test2025-frozen`)

Opened at the user's request on 2026-12-09 after writing `configs/trackB_2025_freeze.json`
(sha256 5c349425…4235, written before any 2025 read; code hash recorded). Only 2025 was unlocked
(freeze-gated loader, `wla.data.build_test_snapshot`); **2026 remains sealed**. One fit on 2018–2024
(early stopping on the last 8 races of 2024), no tuning after unblinding. 2025 in processed v0.4:
23 races, 25,657 driver-laps.

**Pre-registered primary result: CONFIRMED** — LightGBM beats persistence at H=1 on all five primary
targets with the 99% (Bonferroni) race-bootstrap CI entirely below zero.

| target (H=1) | 2025 skill vs persistence | 2024 validation skill | 99% CI of per-race MAE diff | races better |
|---|---|---|---|---|
| LapTimeRel | 0.192 | 0.195 | [−0.00111, −0.00077] | 23/23 |
| LapTimeSec (s) | 0.435 | 0.296 | [−1.485, −0.944] | 23/23 |
| PaceRel3 | 0.302 | 0.305 | [−0.00069, −0.00046] | 23/23 |
| GapToLeader (s) | 0.471 | 0.461 | [−1.424, −0.958] | 23/23 |
| GapPairFixed (s) | 0.242 | 0.255 | [−0.490, −0.266] | 22/23 |
| GapToAhead (diagnostic) | 0.157 | 0.142 | [−0.209, −0.141] | 23/23 |

Secondary (all pre-specified):
- vs ARX: LightGBM better on every target and horizon, 22–23/23 races, all 95% CIs below 0.
- H=3 skill: 0.218 / 0.346 / 0.190 / 0.432 / 0.152 / 0.156; H=5: 0.229 / 0.401 / 0.187 / 0.399 / 0.133 / 0.140 (order as above); every LightGBM vs persistence CI below 0.
- 80% interval coverage (artifact `artifacts/dyn-lgbm-h1-le2024`, trained on the same races): 0.798 / 0.836 / 0.793 / 0.814 / 0.798 / 0.798 — all within 5 points of nominal (LapTimeSec slightly wide).
- Events: pit entry Brier 0.0271 vs prevalence 0.0290, PR-AUC 0.156 (base rate 0.030), ROC-AUC 0.80; position class log loss 0.420 vs prior 0.593.
- Persistence MAE for LapTimeSec is lower in 2025 (2.72 s) than in 2024 (3.94 s), so the higher 2025 skill on that target partly reflects a different mix of disrupted laps; it is not claimed as an improvement.

Status: Track B LightGBM is confirmed **offline and lap-aligned**. It is still not live-ready.

## Website integration (2026-12-09)

`data/artifacts/dynamics-lgbm-v0.1` covers all 71 replayable races (every driver-lap the release
in-race models score). Measured on the export itself: 2024 skill 0.292 / 0.459 / 0.252 (lap time /
gap to leader / gap to car ahead), 80% coverage 0.777 / 0.804 / 0.782; 2025 skill 0.421 / 0.470 /
0.238, coverage 0.835 / 0.815 / 0.799 (2025 now includes R6 Miami from the repaired production data).
2026 is inference only: no metric computed and no interval shown.
