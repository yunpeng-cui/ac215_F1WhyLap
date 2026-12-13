# WhyLap In-Race Experiments and Sequence-Model Research

**Reporting window:** 24–31 October 2026\
**Primary validation:** 24 expanding-window folds from the 2024 season\
**Sealed test:** 2025–2026, not opened for model selection\
**Primary metric:** win Brier score, lower is better

This report consolidates the in-race modelling, feature, experiment-tracking, explainability and
sequence-research work completed this week. Numbers are taken from W&B summaries and the
reproducible local manifests. Vertex AI work is still in progress and is not included as a
completed result.

## 1. Evaluation contract

The unit scored by the in-race task is one driver at the end of one completed lap. The label is
whether that driver eventually wins the race. Within a race-lap snapshot, win probabilities are
normalised across the eligible field to sum to one.

The processed `v0.4` table contains 206,875 rows from 187 races. The large row count must not be
treated as 206,875 independent race outcomes: the same winner label is repeated for every lap of
a driver-race. Capacity and statistical uncertainty are therefore assessed at race level.

For validation race `r`, training uses races strictly earlier than `r`, then refits for the next
race. The 24 races of 2024 form the validation sequence. Model selection uses:

- overall win Brier as the primary metric;
- late-race Brier (75–100% progress) as a product-relevant guardrail;
- race-weighted Brier so long races do not dominate solely by row count;
- top-pick accuracy as a ranking measure;
- paired race bootstrap intervals and races won, rather than mean differences alone.

The leader rule assigns probability one to the current P1 car. It is deliberately difficult to
beat late in a race and provides a useful sanity baseline.

## 2. Data and feature work

### Source and processing changes

- Added OpenF1 collection for 2023 onward and used it for 2026 sessions.
- Merged 2018–2025 history and 2026 data into processed version `v0.4`.
- Added sectors, speeds, weather, pit-lane timing and race-control counts.
- Added per-race quality gates and cross-source comparisons against the older FastF1 data.
- Added snapshot ordering checks so within-lap models are never trained on accidentally separated
  one-row groups.

### Feature families

| Set | Main content | Finding |
|---|---|---|
| F0 | Position, gaps, pace, tyres, stops, remaining laps, flags, grid, qualifying gap, team form | Stable base contract |
| F1 | Neutralisation state, pit cost, field strategy context | Only consistently useful increment; retained for deployment |
| F2 | Circuit/team-mate/lapping context | Improves overall mean for LightGBM but can weaken late-race performance |
| F3 | Gap derivatives | Small and inconsistent gain |
| F4 | Driver/team identity and rolling history | Harmful and largely redundant with fresher F0 signals |

F4 was rebuilt from expanding career means to rolling ten-race features, reducing feature staleness,
but model performance did not recover. The main diagnosis is redundancy: the ten-race team form
is correlated about `0.934` with the existing three-race `TeamForm3`, while other identity/history
proxies overlap with grid and current race state. Stronger regularisation recovered only a small
fraction of the loss.

## 3. Models tested

| Model | Role | Best or representative result | Decision |
|---|---|---:|---|
| Leader rule | Non-learned reference | 0.02799 overall / 0.01110 late | Baseline only |
| Logistic regression | Original deployed baseline | 0.02332 / 0.01581 | Superseded; late-race weakness |
| Conditional logit | Within-lap competitive softmax | 0.01934 / 0.01068, top-pick 0.794 | Retain |
| LightGBM F0+F1 | Nonlinear deployed candidate | 0.01996 / 0.00966 | Retain |
| LightGBM F0+F1+F2 | Best LightGBM mean | 0.01899 / 0.01020 | Research-best configuration |
| EBM F0+F1 | Additive/interpretable candidate | **0.01876 / 0.00940** | Retain |
| Hierarchical driver/team effects | Partial-pooling identity hypothesis | About +0.00010, no meaningful gain | Stop |
| LambdaMART | Listwise/ranking hypothesis | Best 0.02062 / 0.01128; top-pick 0.735 | Stop |
| History LightGBM | Four-lap history window | 0.01907 / 0.01082 | Strong sequence-input baseline |
| Neural window models | Winner and forecast multitask variants | See Section 7 | No-go for GRU/TCN escalation |

The headline ranking should not be read as proof that EBM is better. The leading configurations
are separated by less than the race-to-race noise; paired bootstrap intervals between the three
deployed candidates include zero.

## 4. W&B experiment record

The classical-model project is `whylap-inrace`. A local audit found 116 W&B run directories,
including duplicate, exploratory and failed runs; the experiment notebook records 63 completed
configurations, 34 of which passed the late-race guardrail. Each full backtest streamed one row per
validation race and recorded configuration, data version, code state, elapsed time, running Brier,
late Brier, top-pick, calibration and convergence counts.

The sequence project is `whylap-sequence`. Its full validation group is
`full-2024-24folds`, with suite run
[hcjgy42x](https://forge.coreweave.com/wandb/xsheng-harvard-university/whylap-sequence/runs/hcjgy42x).
The group contains reference and candidate runs for all twelve reported variants. A prior suite
run `gx3hld7h` crashed during JSON serialisation of a NumPy round number, wrote no valid result,
and is superseded by `hcjgy42x`.

Key full-validation W&B runs:

| Variant | W&B run |
|---|---|
| Conditional logit | [1gx9fe4x](https://forge.coreweave.com/wandb/xsheng-harvard-university/whylap-sequence/runs/1gx9fe4x) |
| LightGBM F0+F1 | [f5497ole](https://forge.coreweave.com/wandb/xsheng-harvard-university/whylap-sequence/runs/f5497ole) |
| EBM | [41esva53](https://forge.coreweave.com/wandb/xsheng-harvard-university/whylap-sequence/runs/41esva53) |
| History LightGBM | [qx41t821](https://forge.coreweave.com/wandb/xsheng-harvard-university/whylap-sequence/runs/qx41t821) |
| Scratch neural winner | [oa0spf8w](https://forge.coreweave.com/wandb/xsheng-harvard-university/whylap-sequence/runs/oa0spf8w) |
| Pretrain then fine-tune | [8ro4nixw](https://forge.coreweave.com/wandb/xsheng-harvard-university/whylap-sequence/runs/8ro4nixw) |
| Joint multitask | [bpimzcko](https://forge.coreweave.com/wandb/xsheng-harvard-university/whylap-sequence/runs/bpimzcko) |

### Validation-score visualisation

```mermaid
xychart-beta
    title "2024 expanding-window validation: row-pooled win Brier"
    x-axis ["Leader", "CondLogit", "LGBM", "EBM", "LGBM+F2", "History LGBM", "Scratch", "Joint"]
    y-axis "Brier (lower is better)" 0.016 0.030
    bar [0.02799, 0.01934, 0.01996, 0.01876, 0.01899, 0.01907, 0.01930, 0.01949]
```

### Race-weighted sequence comparison

```mermaid
xychart-beta
    title "Sequence study: race-weighted win Brier"
    x-axis ["History tree", "Scratch", "Pretrain+FT", "Small LR", "Frozen", "Joint"]
    y-axis "Brier (lower is better)" 0.016 0.031
    bar [0.01831, 0.01830, 0.01902, 0.02134, 0.02909, 0.01844]
```

These charts show mean performance, not uncertainty. The paired race intervals in Section 7 are
the basis for model decisions.

## 5. Hyperparameter and ablation conclusions

### Conditional logit

The useful regularisation region is close to zero. `l2=0`, `1e-5`, and `1e-4` are very close;
stronger regularisation degrades performance. The deployment value `1e-5` is a stable near-zero
choice rather than evidence of a sharply identified optimum.

### LightGBM

Tree count is the capacity control with the clearest effect. Very large ensembles overfit the
repeated driver-race labels. An early single-fold learning curve moved from approximately
`0.02056` at 50 trees to `0.02386` at 400 and `0.02728` at 2,000. Later full sweeps placed useful
configurations around 80–100 trees.

For F0+F1+F2:

| Trees | Overall Brier | Late Brier |
|---:|---:|---:|
| 60 | 0.01930 | 0.01065 |
| 80 | 0.01901 | 0.01025 |
| 100 | **0.01899** | **0.01020** |

`num_leaves`, `min_child_samples`, and `reg_lambda` produced smaller and non-monotonic changes at
the tested scale. Single-fold patterns were repeatedly overturned by the 24-race sweep; they
should not be used as tuning conclusions without paired evidence.

### EBM

Library defaults were too slow and overfit. The selected configuration uses learning rate `0.10`,
`200` rounds, `10` interactions, `64` bins and one outer bag. Adding interactions improved the
probe, and refitting every validation race overturned an earlier, incorrect conclusion that EBM
was 38% worse. Its final 24-fold result is 0.01876 overall and 0.00940 late.

### LambdaMART

The score-to-probability temperature showed a U-shaped response:

| Temperature | Overall Brier | Late Brier |
|---:|---:|---:|
| 0.1 | 0.02563 | 0.01375 |
| 0.2 | 0.02358 | 0.01278 |
| 0.5 | **0.02062** | **0.01128** |
| 1.0 | 0.02143 | 0.01206 |
| 2.0 | 0.03249 | 0.02715 |
| 4.0 | 0.04314 | 0.04270 |

The best configuration still failed the late guardrail and had the weakest top-pick score among
the serious candidates. Calibration alone would not rescue it.

## 6. Final fixed-model results

| Model | Race-weighted | Row-pooled | Early (rw) | Middle (rw) | Late (rw) | Top-pick |
|---|---:|---:|---:|---:|---:|---:|
| Leader rule | 0.02698 | 0.02799 | 0.04028 | 0.02914 | 0.01036 | 0.742 |
| Conditional logit F0+F1 | 0.01853 | 0.01934 | 0.02879 | 0.01801 | 0.00985 | **0.794** |
| LightGBM F0+F1 | 0.01925 | 0.01996 | 0.02669 | 0.02107 | 0.00878 | 0.756 |
| EBM F0+F1 | 0.01819 | **0.01876** | 0.02672 | 0.01900 | **0.00867** | 0.776 |
| LightGBM F0+F1+F2 | **0.01818** | 0.01899 | **0.02514** | 0.01937 | 0.00933 | 0.770 |

The differences between EBM, F2 LightGBM and the conditional logit are not statistically resolved.
This motivated serving the three F0+F1 deployment candidates side by side.

## 7. Sequence-model feasibility study

### Proposal tested

The original idea was to treat each driver's evolving state as a sequence, pretrain on next-lap
state prediction, then fine-tune a winner classifier. The experiment deliberately began with a
small causal model before committing to a GRU, TCN or Transformer.

The implemented model uses:

- the current and previous three laps (`history=4`) for each driver;
- explicit missing-history masks;
- 19 state inputs and six forecast targets;
- a shared 24-dimensional tanh encoder;
- permutation-invariant same-lap field context (mean, standard deviation, minimum and maximum);
- a masked within-field softmax winner head;
- a next-state-delta forecast head.

This is a causal-window feasibility model, not a generative language model. Continuous race-state
vectors are not treated as arbitrary discrete word tokens.

### Variants

| Variant | Training treatment |
|---|---|
| `history1_lightgbm` | Current state only, same tree controls |
| `history_lightgbm` | Current + previous three laps |
| `scratch_winner` | Neural encoder trained only for the winner task |
| `pretrain_finetune` | Next-state pretraining, then winner fine-tuning |
| `pretrain_smalllr` | Fine-tuning with a very small encoder learning rate |
| `pretrain_frozen` | Frozen pretrained encoder |
| `joint_multitask` | Joint winner + next-state loss; λ selected inside historical data |

For the joint model, λ was selected as `0.25` in 15 folds, `1` in four, and `4` in five. Selection
used eight historical inner-validation races within each fold, never the target race.

### Winner-task result

| Variant | Race-weighted Brier | Row Brier | Late (rw) | Top-pick |
|---|---:|---:|---:|---:|
| History LightGBM | **0.01831** | **0.01907** | 0.01033 | 0.771 |
| Scratch winner | 0.01830 | 0.01930 | 0.00868 | **0.789** |
| Pretrain + fine-tune | 0.01902 | 0.02003 | 0.00864 | 0.762 |
| Small encoder LR | 0.02134 | 0.02217 | 0.01122 | 0.749 |
| Frozen encoder | 0.02909 | 0.02944 | 0.02094 | 0.708 |
| Joint multitask | 0.01844 | 0.01949 | **0.00856** | 0.774 |

The joint model versus history LightGBM has mean race-weighted Δ `+0.00012` with 95% paired
bootstrap interval `[−0.00269, +0.00262]`; it is better in only 6 of 24 races. The scratch model
also beats history LightGBM in only 6 of 24. These means are statistically tied, but the
pre-registered majority criterion fails.

Adding three past laps to the tree baseline does show real signal: history LightGBM improves on
the one-lap tree by `−0.00129` race-weighted Brier, with CI `[−0.00253, −0.00024]`. The result says
history matters; it does not say a neural encoder is needed to use it.

### One-lap forecast result

| Target | Persistence or rule | Pretrain only | Joint multitask | Interpretation |
|---|---:|---:|---:|---|
| Position Δ MAE | **0.283** | 0.338 | 0.346 | No model beats “no change” reliably |
| Position Δ RMSE | 0.860 | **0.679** | 0.703 | Smaller large-error tail, not reliable overtake calls |
| Gap-to-leader MAE (s) | 2.539 | **2.139** | 2.166 | Useful smooth-dynamics signal |
| Gap-to-leader RMSE (s) | 5.955 | **4.651** | 4.915 | 17–22% improvement over persistence |
| PaceRel3 MAE | 0.00218 | **0.00204** | 0.00217 | Very small gain |
| TyreLife MAE | ageing rule **0.552** | 0.554 | 0.817 | Trivial +1 rule remains best |
| Next-lap pit entry AP | base rate 0.030 | **0.162** | 0.071 | Above chance, but no useful 0.5-threshold recall |

Fine-tuning the pretrained encoder for the winner objective destroys most forecast skill. Joint
training preserves much of it while matching scratch winner performance, but does not improve the
winner task. Nothing in these results supports predicting a specific overtake location or lap.

### Decision

The pre-registered no-go condition triggered: history LightGBM beat both the joint and scratch
neural variants in 18 of 24 races, and no neural variant beat every fixed baseline with a paired
interval below zero. Do not escalate to a larger GRU, TCN or Transformer on this evidence.

Retain the sequence work as a labelled one-lap forecasting research track, particularly for gap,
pace and pit-entry ranking. Future forecasts must remain separate from causal explanations of the
winner probability.

## 8. Explainability and product-facing model work

- Added one explanation interface across conditional logit coefficients, EBM shape terms and
  LightGBM TreeSHAP contributions.
- Decomposed both the selected driver's score movement and the competing field movement before
  converting the result to probability-point language.
- Added deterministic English evidence rendering, model/version identifiers and explanation
  consistency checks.
- Added live and simulated-live explanation panels for all three models.
- Added an agent path constrained by race/lap context. The language model receives tool outputs
  rather than raw unrestricted artifacts.

These product changes are still being refined by a separate coding agent. The current uncommitted
files include explanation, Agent, Simulated Live, live-runner and API changes, so they should not
be described as merged production behavior until reviewed and committed.

## 9. Issues and open risks found in this audit

1. **The working branch is not merged.** `sia/in-race` is 37 commits ahead of `origin/main`.
   Tomorrow's tested local version therefore does not automatically equal the main branch or the
   Cloud Run deployment.
2. **The worktree is dirty.** Claude currently has uncommitted changes in frontend explanations,
   Agent, Simulated Live, live-runner and API files. Do not switch/reset branches or build release
   evidence without first coordinating those edits.
3. **Vertex AI is still pending.** Existing status documentation says 0% for Vertex training and
   pipeline. Do not claim a Vertex pipeline until its run, artifacts and deployment path are
   verified.
4. **The live race is locally produced.** The laptop writes live JSON artifacts; Cloud Run does
   not automatically see them. Shared viewing still needs a tunnel or a verified cloud ingestion
   design.
5. **OpenF1 is a race-day dependency.** A 31 October outage returned HTTP 502 from every endpoint.
   Authentication, availability and rate budget must be checked before the race.
6. **Race entry remains fragile.** `HIR` is missing from identity mapping, the official grid can
   differ from qualifying, and the race roster appears only close to the session.
7. **Validation is lap-aligned, not wall-clock as-of.** The sequence audit measured an 85-second
   median and 215-second P95 completion spread inside a nominal same-lap snapshot. Current scores
   are retrospective lap comparisons, not proof of fully live-safe evaluation.
8. **2026 is a distribution shift.** New regulations change the relationship between historical
   features and outcomes. Tomorrow's probabilities require explicit uncertainty language.
9. **Classical W&B history contains duplicates and exploratory runs.** The local 116-run count is
   not 116 unique completed experiments. Final reporting should use the selected run manifests,
   not directory count.
10. **Some narrative docs are stale.** `docs/modeling/EXPERIMENTS.md` contains chronological notes that
    preserve early conclusions later overturned by full runs. This report uses the final 24-fold
    artifacts and should be treated as the current summary.
11. **One API test has not been updated for the explanation capability.** The API suite currently
    reports 32 passes and one failure because `test_catalog_uses_real_prerace_artifact` expects an
    exact capabilities dictionary while the API now adds `explanations: false`. This is a test
    contract mismatch, not evidence that the endpoint cannot serve the catalog; update the expected
    schema or assert the required fields individually.
12. **The checked-in frontend build directory is locked on this Windows machine.** The normal
    `npm run build` cannot remove one old CSS asset under `frontend/dist`. Building the same source
    to a fresh output directory succeeds (51 modules transformed), so the source compiles; close
    the process holding `dist` before producing the release build.
13. **The current trainer environment cannot load EBM's native library.** The full trainer suite
    reaches non-EBM tests, but EBM fixtures fail with `Could not find libebm shared library` even
    though `interpret-core>=0.7.8` is locked. Recreate and verify the environment on the release
    machine or container before treating the EBM live artifact as reproducible there.
14. **Pytest temporary-directory access is broken in the current Windows session.** Collector and
    trainer tests that request `tmp_path` fail with `WinError 5` even when an explicit base directory
    is supplied. This is an environment/access-control problem and currently prevents a clean local
    all-green suite; it should be rerun in the project container or a clean shell before release.

## 10. Next steps

- Run tomorrow's Mexico live session using the local three-model pipeline and record operational
  evidence, failures and recovery time.
- Resolve `HIR` identity and verify the official starting grid before lights out.
- Merge or archive the 37-commit branch through a reviewed PR; do not depend on an unmerged laptop
  state.
- Finish Vertex AI work, then append architecture, run IDs, artifact lineage, cost and deployment
  evidence to both weekly documents.
- Preserve 2025–2026 as a sealed model test until the team explicitly approves opening it.
- If sequence forecasting continues, focus on event-aware gap/pit-entry forecasts and wall-clock
  as-of evaluation before increasing model size.
