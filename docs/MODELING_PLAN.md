# In-race model: feature engineering and model selection

Draft, 2026-10-29. Goal: better probabilities **and** an explanation a commentator could say out
loud. Nothing here is implemented yet.

---

## 1. What is actually wrong with the current model

Measured, not assumed.

**It loses to the trivial baseline late in a race.** Held-out test metrics by race stage:

| stage | win Brier (model) | win Brier (leader baseline) | podium Brier (model) | (top-3 baseline) |
|---|---|---|---|---|
| 0-25% | 0.0264 | 0.0323 | 0.0582 | 0.0780 |
| 25-50% | 0.0255 | 0.0337 | 0.0576 | 0.0934 |
| 50-75% | 0.0211 | 0.0254 | 0.0481 | 0.0599 |
| **75-100%** | **0.0167** | **0.0114** ← loses | **0.0384** | **0.0271** ← loses |

Ranking stays good in that stage (top-pick 0.9157 against 0.9003), so the ordering is right and
the *numbers* are wrong. That is a calibration and expressiveness problem, not a signal problem.

**Why.** Logistic regression is linear in the features. It cannot represent "the gap to the leader
decides everything under green flag and nothing at all under a safety car" — that is an
interaction. Under a safety car the field compresses and `GapToLeader`, the model's most important
input, collapses toward zero for everyone, exactly when the race is most volatile.

**Two protocol faults.**
- There is no validation split. Any hyperparameter chosen by looking at the test metrics has
  already leaked.
- A single chronological split means the model evaluated on race 170 was trained on data ending at
  race 124 — 46 races stale. In production you retrain after every race, so the evaluation
  understates what a deployed model would do.

**And the data has moved.** 2026 against 2025, on the merged table:

| feature | 2025 mean | 2026 mean | shift in 2025 SDs |
|---|---|---|---|
| QualiGapPct | 0.743 | 1.243 | **+1.02** |
| TrackTemp | 34.79 | 39.70 | +0.49 |
| GapToLeader | 37.18 | 50.40 | +0.40 |
| PaceRel3 | 1.000 | 1.003 | +0.33 (SD doubled: 0.011 -> 0.026) |

The qualifying spread doubled and races are 36% more strung out. That is the 2026 rule change
(new power units, active aero, no DRS) showing up in the data. A model fitted on 2018-2025 is
predicting a measurably different sport, which is the strongest argument for retraining on a
rolling window rather than a fixed split.

---

## 2. Prior work, and what we take from it

There is **no published lap-by-lap F1 win probability model** that we could find, with one recent
exception. The useful references:

- **[Pitwall (arXiv 2607.06495, 2026)](https://arxiv.org/abs/2607.06495)** — the closest thing to
  our end goal: a calibrated real-time Monte Carlo engine for F1 that produces live win
  probabilities *and* natural-language strategy briefings. Runs N=2,000 per-lap race
  continuations, calibrated on 2018-2024, validated on held-out 2025-2026, held-out Brier 0.0745,
  winner in the top three in 90.3% of 155 backtests. **What we take:** (a) simulation is a
  legitimate alternative to direct classification, and it answers counterfactuals ("what if he
  pits now?") that a classifier cannot; (b) its faithfulness architecture — split every generated
  sentence into typed factual claims and verify each against the probabilistic state — is exactly
  how our commentary agent should be built; (c) its own finding that *calibration-optimal settings
  are not necessarily decision-optimal*.
- **[Rank Position Forecasting in Car Racing (arXiv 2010.01707)](https://arxiv.org/pdf/2010.01707)**
  — Indy 500, race as a lap sequence, compares SVM / random forest / ARIMA / DeepAR. **What we
  take:** their deep sequence model "performs not well around pit stop". Pit stops break
  sequential models in exactly the place our model is weakest. Do not reach for an LSTM first.
- **[Pit stop prediction, Frontiers in AI 2025](https://www.frontiersin.org/journals/artificial-intelligence/articles/10.3389/frai.2025.1673148/full)**
  — Bi-LSTM on FastF1 2020-2024, F1-score 0.81 for pit windows, explicitly handles safety car and
  wet conditions. Predicts *whether a driver pits*, not who wins. Useful later as an input feature.
- **[Explainable Boosting Machines in sport](https://arxiv.org/pdf/2105.13778)** — a soccer
  expected-goals paper chooses an EBM over gradient boosting specifically because its predictions
  "can more easily be explained to practitioners".
- **[EBM calibration study](https://arxiv.org/pdf/2503.21321)** — in car insurance, "EBM without
  interactions ... stand out for their superior calibration quality".
- **[Rolling isotonic calibration, Bundesliga](https://journals.sagepub.com/doi/10.1177/22150218261416681)**
  — calibrates per outcome on a rolling two-season window, clips to [0.05, 0.95], renormalises.
  Counter-evidence worth respecting: a college-football audit rejected isotonic calibration
  because it *raised* Brier by 0.0119 walk-forward. Treat calibration as an experiment, not a step.

---

## 3. Feature engineering

### Tier 1 — buildable from data already in hand, zero new collection

Ordered by expected value. Items 1-3 target the measured failure directly.

1. **Safety car as a state, not a flag.** Today: `is_sc` is a per-lap boolean. Add
   `laps_since_sc_start`, `laps_under_sc`, `sc_just_ended`, and crucially
   `gap_to_leader_before_sc` — the gap the driver had when the safety car came out, carried
   through the neutralisation. This restores the signal the compression destroys.
2. **Pit stop duration.** `pit_duration` / `stop_duration` from OpenF1, derivable from
   `PitInTime`/`PitOutTime` in v0.2. A stop four seconds slow decides the position battle. Today
   only the binary `PitThisLap` exists.
3. **Field strategy state.** `OwesStop` is per-driver. Add `cars_ahead_owing_stop`,
   `cars_behind_owing_stop`, `median_tyre_age_ahead`. This is the whole meaning of undercut and
   overcut, and it is currently invisible to the model.
4. **Circuit identity and overtaking difficulty.** No track feature exists at all, so Monaco P3 and
   Monza P3 look identical. Add `circuit_id` (categorical) and a leakage-free
   `historical_overtakes_per_race` computed only from *earlier* races.
5. **Teammate reference.** `gap_to_teammate`, `position_vs_teammate`. The standard way to separate
   "the car is fast" from "the driver is fast".
6. **Lapped status.** `laps_down`, `is_lapped`. Gaps are capped at 180s, so being lapped is
   currently indistinguishable from being 180 seconds behind.
7. **Sector-level pace.** `Sector1/2/3Time` and the four speed traps are **already in raw v0.2 and
   v0.3 and completely unused**. Gives per-sector relative pace, and enables sub-lap prediction
   (see §6).
8. **Race control.** The `race_control` table is collected and unused: pending penalties,
   investigations, DRS enabled/disabled.
9. **Weather trend.** Track drying or wetting, not just the current value.
10. **Explicit interactions** for whichever model cannot learn them:
    `GapToLeader x is_sc`, `GapToLeader x LapsRemaining`, `TyreLife x Compound`,
    `Position x RaceProgress`.

### Tier 2 — needs car position data (OpenF1, 2023 onwards only)

11. **Track-distance gap in metres** instead of seconds. Survives safety car compression, unlike
    the time gap.
12. **DRS / following window**: within one second at the detection point. (Note: DRS does not exist
    in 2026, so this is a historical feature and must be allowed to be absent.)
13. **Clean air**: is the car ahead in the same corner sequence, not merely N seconds ahead.

Tier 2 splits the dataset — these features exist for 2023+ only. Either train on 2023+ alone
(≈88 races) or let the model handle structured missingness. Decide after Tier 1 is measured.

---

## 4. Model selection

| | model | why | interpretability |
|---|---|---|---|
| **A** | Logistic regression (current) | the baseline to beat; keep it running | coefficients, already understood |
| **B** | **LightGBM, monotonic constraints** | learns the gap-x-safety-car interaction natively, which is the measured failure | constraints force sane behaviour (better position never lowers win probability); SHAP for per-prediction |
| **C** | **Explainable Boosting Machine** | a GAM: each feature gets a shape function you can **plot and show on screen** | the strongest option for a live-commentary product; literature reports accuracy comparable to GBM and better calibration |
| **D** | Monte Carlo continuation (Pitwall-style) | answers counterfactuals; exactly one winner by construction | "in 2,000 simulations he won 1,412" is the most human explanation of all |

**Recommendation: run B and C against A, in that order, on Tier 1 features.** Both are a few days
of work and directly attack the measured defect. D is a different project — it needs lap-time, pit
and overtaking sub-models — and belongs after MS3, though its faithfulness architecture should
shape the commentary agent now.

**Why C matters for your product specifically.** The goal is not only a number but a reason. An
EBM lets the UI draw the actual curve: *win probability against gap to leader, holding everything
else fixed*, with the driver's current position marked on it. That is a far better on-screen
explanation than a SHAP bar chart, and it is the model itself, not a post-hoc approximation.

**Calibration** is an experiment, not a default. Fit isotonic and Platt on the validation split,
measure on test, and keep only what improves Brier. One published audit rejected isotonic on
exactly this kind of walk-forward test.

---

## 5. Evaluation protocol (this changes first, before any model work)

1. **Expanding-window backtest.** For each test race *i*, train on every race before *i*. ~46
   retrains at a few seconds each for logistic regression; minutes for LightGBM. This is both the
   honest simulation of deployment and the thing that lets the model absorb the 2026 rule change.
2. **A real validation split**, chronologically between train and test, for every tuning decision.
3. **Metrics, always against the leader baseline**: Brier overall and by race stage, log loss,
   expected calibration error, reliability diagram, top-pick accuracy.
4. **Report 2026 separately.** It is a different regulation era, and the distribution shift in §1
   says so numerically.
5. **Every run tracked** (config, data version, code commit, metrics). This is where W&B earns its
   place for free — ~46 runs per experiment is precisely what it is for.

---

## 6. A near-free win, with one correction

The model predicts once per lap (~90 seconds). Absolute sector timestamps allow **three updates
per lap** (~30 seconds) with no new data source and no subscription. For a live product and a
replay animation that is the difference between a scoreboard and something that feels live.

**Correction to an earlier claim:** `Sector1/2/3SessionTime` is present in `raw/v0.2` (FastF1) but
**not** in `raw/v0.3` — the OpenF1 collector does not write it. It is derivable, because OpenF1
gives `date_start` plus `duration_sector_1/2/3`, so the absolute timestamp is the lap start plus
the cumulative sector durations. Three columns to add to `collect_openf1.py`, then 2026 matches.

Same situation for `FreshTyre` (v0.2 only; OpenF1 gives `tyre_age_at_start`, so
`FreshTyre = tyre_age_at_start == 0`).

Genuinely unavailable from OpenF1, and therefore unusable as a feature across all 188 races:
`SpeedFL`, `IsPersonalBest`, `Deleted` / `DeletedReason`.

---

## 7. Order of work

1. Expanding-window backtest harness + validation split (changes evaluation only, no model change)
2. Tier 1 features, measured one group at a time against the baseline
3. LightGBM with monotonic constraints; EBM in parallel
4. Calibration experiment
5. Interpretability layer: EBM shape functions for the UI, SHAP for per-prediction, both exposed
   through the API as structured claims the agent can cite rather than paraphrase
6. Tier 2 position features, after the animation has made the data available anyway


---

## 8. Build log (2026-10-29)

**Harness.** `src/model-trainer/backtest.py`. Expanding window over a season-boundary split:
training pool through 2023, validation 2024, test 2025-2026. Model-agnostic (takes a factory),
config-driven, seeded, writes a `run.json` manifest with the data version, code commit and every
metric. 31 tests, the important one intercepting each `fit` call to prove no model ever saw the
race it was about to predict.

**Features.** `src/model-trainer/features.py`, three sets, applied with `--features F1,F2,F3`:

| set | what |
|---|---|
| F1 | safety car as a state (`laps_since_neutral_start`, `gap_to_leader_before_neutral`, `gap_compression`), pit cost, field strategy (`cars_ahead_owing_stop`, `tyre_age_delta_vs_ahead`) |
| F2 | circuit identity and its historical tightness, teammate reference, lapped state |
| F3 | the derivatives the snapshots lack: `ahead_delta_1/3`, `closing_rate_ahead`, `laps_to_catch_ahead` |

Every family has a test that plants a future value and checks it cannot reach the past.

**Newly processed raw columns** (`--use-extra`): sector and speed-trap pace relative to the
field, the full weather set, qualifying detail, and the race control counts. These are carried in
the processed table but deliberately kept out of `FEATURES`, which is the contract the deployed
model reads; selecting among them is a modelling decision, not a processing one.

**Exact pit lane time.** `PitLaneTime` is now computed in the processor. The two sources agree:
on 2025 round 1 all 82 stops match with a median difference of 0.07s and a correlation of 0.9994.
The published `pit_duration` is used where a version provides it, and the in-lap/out-lap pair is
stitched where it does not. `stop_duration` (the stationary time quoted on television) is empty
for 2026 and is not relied on.

**Cost of a retrain.** Logistic regression: 4-6s per retrain (two models), so a 24-race
validation sweep is about two minutes. Per-race retraining is comfortably affordable and does not
need to be thinned. Building the derived features is the slower half: F1 about 190s and F2 about
460s over the full 207k rows, once per run, which is worth optimising before the model sweep
widens.


---

## 9. First results (2026-10-29, validation period, logistic regression)

Expanding window over 2024's 24 races, training on everything before each one.

| run | sets | win Brier | vs F0 | top pick | late race (75-100%) | vs leader baseline |
|---|---|---|---|---|---|---|
| f0 | - | 0.02332 | - | 0.7514 | 0.01581 | **loses** (0.01110) |
| f0-f1 | F1 | 0.02102 | +9.9% | 0.7722 | **0.01096** | **beats** |
| f0-f1-f2 | F1+F2 | 0.02125 | +8.9% | 0.7791 | 0.01231 | loses |
| f0-f1-f2-f3 | F1+F2+F3 | 0.02113 | +9.4% | 0.7825 | 0.01238 | loses |
| f0-all-extra | F1+F2+F3 + processed columns | 0.02066 | +11.4% | 0.7784 | 0.01194 | loses |

**The differences are small, so they were tested rather than read off.** Paired per-race
comparison over the same 24 races, which cancels race difficulty:

- **Every feature set beats F0**, over the whole race (t = 2.9 to 4.0) and in the late race
  (t = 3.7 to 5.7). This is solid.
- **Over the whole race, no feature set is distinguishable from any other** (every |t| < 1.5).
  The apparent ranking between F1 and F1+F2+F3 is noise: the race-to-race spread of win Brier
  within a single configuration is 0.0149, against differences of about 0.0005.
- **In the late race, F1 alone is genuinely better than F1+F2** (t = -2.7) **and than F1+F2+F3**
  (t = -2.4).

**Reading.** F1 does what it was designed to do: `gap_to_leader_before_neutral` restores the
signal a safety car destroys, and it is the only configuration that beats the trivial "the leader
wins" baseline in the closing quarter of a race. Everything added on top buys nothing on average
and measurably costs accuracy exactly where the model was weakest.

That pattern is what a single global linear fit looks like when it runs out of capacity: more
columns let it fit the bulk of the data, which is early and mid race, by diluting the
regime-specific behaviour that matters at the end. It is the clearest possible argument for the
next step in section 4 - a model that can represent the interaction rather than average over it.

**Next:** LightGBM with monotonic constraints and an EBM, both on F0+F1, measured by this same
harness. Then an ablation inside F1 to find which of the three groups carries the gain.

---

## Candidate 10: a sequence model over laps

Written 2026-10-29 as a plan, not as a result. Nothing here has been run.

### What a token is

A token is **one driver's state on one lap**: the same vector the other models take as a row.
A lap is therefore a *set* of tokens, one per car still running, and a race is a sequence of
those sets. This is the definition that was agreed, and it is worth being exact about what it
implies, because the obvious encoder is wrong for it.

Rows within a lap have **no order**. The cars have an order - their positions - but that is a
*feature*, not a sequence index. An encoder that reads the rows as a sequence will learn
something from the order they happen to sit in the table, which is an artefact. So the within-lap
encoder has to be **permutation-equivariant**: permuting the cars must permute the outputs and
change nothing else. Self-attention without positional encoding has exactly that property; an
LSTM over the rows does not.

Across laps the order is real and causal, so the across-lap model is an ordinary sequence model
with a **causal mask**. A lap may attend to earlier laps and never to later ones.

That gives a two-level shape:

```
within a lap   self-attention over the cars, no positional encoding  -> one vector per car
across laps    causal attention or a recurrence over those vectors   -> one vector per car-lap
head           softmax over the cars in the lap being predicted
```

The head is the same conditional-logit form already in use, so the sequence model replaces the
*scorer* and keeps the probability structure that works.

### What makes this hard here

**There are 123 training races.** Not 134,904 rows: `won` is constant within a driver-race, so
the independent outcomes number about 2,400 and the races about 123. Every candidate so far has
lost accuracy as capacity went up - LightGBM peaked at 80 trees and degraded steadily past it,
the EBM was worse at 500 rounds than at 200. A transformer is far more capacious than either.
The honest prior is that this overfits, and the experiment is worth running to find out *how
badly* and *whether any regularisation closes the gap*, not in the expectation of a win.

**Practice, qualifying and sprint sessions are the obvious way to get more data.** They are
already collected (`collect_sessions.py`, `raw/sessions-v0.1/lap_state/`). They have lap states
but no "who won the race" label, so they can pretrain a representation - next-lap state
prediction, or masked state reconstruction - without touching the win head. That is the main
argument for trying a sequence model at all: it is the only candidate that can use unlabelled
sessions.

**A GPU is probably not needed and should not be assumed.** The sequence is short (50-70 laps),
the set is small (20 cars), and the table is 200k rows. A model small enough not to overfit 123
races is small enough to train on a CPU in minutes. If a run needs a GPU, that is a signal the
model is too big for the data rather than a reason to find a GPU.

### How it would be measured

Identically to everything else, or the comparison is worthless: the expanding window, race-equal
weighted Brier as the primary number, the closing-quarter gate, and a paired per-race t against
the current best. Pretraining on practice and qualifying must respect the same time boundary -
only sessions from strictly earlier races.

### Order of work

1. The data path: assemble lap sets from `processed/v0.4` into padded tensors with a running
   mask, and check it round-trips to the same rows the other models see.
2. The smallest honest model: one attention block within the lap, one across laps, the existing
   softmax head. Measure it. If it cannot match the conditional logit on F0+F1, stop and report.
3. Only if step 2 is close: pretrain on practice and qualifying, and measure the difference the
   extra data makes. That number is the real question this candidate exists to answer.
