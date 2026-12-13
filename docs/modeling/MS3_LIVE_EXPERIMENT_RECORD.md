# WhyLap MS3 live-model experiment record

**As of:** 2026-11-03\
**Full notebook:** [`docs/modeling/EXPERIMENTS.md`](EXPERIMENTS.md)\
**Evidence index:** [`docs/evidence/README.md`](../evidence/README.md)

## 1. Evaluation protocol

- Data: processed `v0.4`, 2018–2026.
- Model selection: 24 races from 2024.
- For each race, fit only on strictly earlier races (expanding-window backtest).
- 2025–2026 remained sealed during model selection.
- Primary metric: race-weighted win Brier, lower is better.
- Guardrail: closing-quarter Brier should beat the current-leader rule.
- Uncertainty: paired per-race bootstrap and races won, not just the mean.

The driver-lap rows are not independent outcomes. One race is the correct cluster for model
comparison because one winner label is repeated across drivers and laps.

## 2. W&B locations

- Classical sweeps: [W&B `whylap-inrace`](https://forge.coreweave.com/wandb/xsheng-harvard-university/whylap-inrace)
- Sequence/full comparison: [W&B `whylap-sequence`, suite `hcjgy42x`](https://forge.coreweave.com/wandb/xsheng-harvard-university/whylap-sequence/runs/hcjgy42x)
- Machine-readable run map: `research/f1-sequence-model/results/full-2024-24folds/wandb_runs.json`
- Reproducible local summary: `research/f1-sequence-model/results/full-2024-24folds/run.json`

W&B is the visualization and collaboration layer; the local JSON/manifests remain the durable
record if a hosted link is unavailable.

## 3. Tuning process and selected configurations

### Conditional Logit

Swept F0–F4 combinations and `l2` from zero through increasingly strong regularization. F1 was
the only stable addition. `l2=0`, `1e-5` and `1e-4` were very close; stronger shrinkage hurt.

**Selected:** F0+F1, `l2=1e-5`.

### LightGBM

Probes first located the useful tree-count range; full 24-race sweeps then compared tree count,
leaves, minimum child size and L2 regularization. Large ensembles overfit repeated lap labels.
Useful configurations clustered around 80–100 trees.

| Trees, F0+F1+F2 | Overall Brier | Late Brier |
|---:|---:|---:|
| 60 | 0.01930 | 0.01065 |
| 80 | 0.01901 | 0.01025 |
| 100 | **0.01899** | **0.01020** |

**Research-best:** F0+F1+F2, 100 trees, 31 leaves, `min_child_samples=1120`,
`reg_lambda=1`.\
**Live deployment:** same parameters on F0+F1, avoiding an extra circuit-history dependency.

### Explainable Boosting Machine

The default EBM was too slow and overfit. Probes reduced bags/rounds and tested interactions;
the final comparison refit it before every validation race.

**Selected:** F0+F1, 10 interactions, learning rate `0.10`, 200 rounds, 64 bins, one outer bag,
early stopping patience 20.

## 4. Final three-model comparison

| Model | Selected features | Race-weighted Brier | Row Brier | Late race-weighted | Top-pick |
|---|---|---:|---:|---:|---:|
| Conditional Logit | F0+F1 | 0.01853 | 0.01934 | 0.00985 | **0.794** |
| LightGBM research-best | F0+F1+F2 | **0.01818** | 0.01899 | 0.00933 | 0.770 |
| EBM | F0+F1 | 0.01819 | **0.01876** | **0.00867** | 0.776 |

The table does **not** establish a winner. EBM versus the best LightGBM was effectively tied
overall; every paired bootstrap interval among the leading candidates included zero. The product
therefore keeps three F0+F1 models side by side. Their disagreement is useful uncertainty
evidence rather than a reason to cherry-pick the best-looking curve.

## 5. Feature and rejected-model conclusions

- F1 (neutralization, pit cost, field strategy) is the only consistently useful feature family.
- F2 can improve LightGBM's mean but is inconsistent late in races.
- F3 gap derivatives show small, unstable gains.
- F4 identity/history features and hierarchical driver/team offsets do not add stable
  out-of-sample value after current race state is known.
- LambdaMART's best temperature (`0.5`) still failed the late-race guardrail.
- A four-lap history LightGBM is competitive, but does not beat the selected fixed models with
  statistical confidence.

## 6. Live test evidence

The Mexico 2026 live runner log is `logs/live_11404.log`:

| Check | Result |
|---|---:|
| Live ticks | 557 |
| Scored ticks | 493 |
| Lap coverage | 1–71 |
| Maximum scored cars | 21 |
| Models | Conditional Logit, LightGBM, EBM |
| Degraded ticks | 0 |
| Primary probability-sum failures | 0 |
| Mean scored-tick duration | 3.4 s |

This is an operational test, not an accuracy evaluation: the race's final result must not be
used to retune the already selected models.

## 7. Post-race retraining evidence

The weekly job is defined by `scripts/weekly_job.py` and `deploy/weekly-retrain.json` and runs as
a Vertex AI Custom Job in `us-east1`, scheduled Mondays at 09:00 UTC.

Evidence currently available in the repository:

- cloud runtime measurement: 133 seconds for three-model fit on `n1-standard-4`;
- data collection: roughly 30 seconds;
- output: `gs://ac215-f1whylap-data/candidates/<season>-<round>/` with `gate.json` and DVC
  pointers;
- deployment behavior: none; a person promotes the candidate;
- tests: `src/model-trainer/tests/test_weekly_job.py` and `test_race_ready.py`.

The fixed-2024 gate is a pipeline-regression tripwire, not a fresh unbiased model score. It checks
for broken joins, missing columns or corrupted training artifacts after adding a race.

## 8. Evidence to capture for the final MS3 submission

1. W&B comparison screenshot showing the three selected runs and pinned Brier/top-pick metrics.
2. Vertex Custom Job details and Cloud Logging `start/done` events.
3. Cloud Scheduler configuration (`0 9 * * MON`, UTC).
4. Live page screenshot during a scored lap and one stale/degraded-state screenshot.
5. GCS candidate directory containing `gate.json` and data pointers.
6. Test output and the exact Git commit used for the demo.
