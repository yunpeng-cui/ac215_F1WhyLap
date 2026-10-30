# Project status

Last updated: 2026-10-29. MS3 is due 2026-11-12, 22:00 ET, on branch `milestone3`.

---

## Built and verified

| Area | State |
|---|---|
| Data collection (FastF1) | `src/data-collector/collect.py`, 7 raw tables. **Blocked**: F1 now requires an F1TV subscription (ADR-004) |
| Data collection (OpenF1) | `src/data-collector/collect_openf1.py`, same raw layout, 2023 onwards. Working |
| Processing | `process.py` (pre-race) and `process_inrace.py` (23 features, per-race quality gate, 23 tests) |
| Training | `train.py` (linear regression) and `train_inrace.py` (two logistic regressions) |
| Backtesting | `backtest.py`: expanding-window harness, one retrain per race, leakage test that intercepts every `fit`. Writes a manifest tying each run to data version, feature list, code commit and config |
| Derived features | `features.py`: F1 neutralisation/pit cost/field strategy, F2 circuit/teammate/lapped, F3 gap derivatives, F4 identity + windowed history (ADR-011) |
| Candidate models | `conditional_logit.py` (Plackett-Luce top-1) and `gbm.py` (LightGBM, monotone constraints, native categoricals). Both tested, both run end to end |
| Experiment tracking | `tracking.py` + `sweep.py`: per-race streaming to W&B, grid over feature sets x hyperparameters, paired per-race significance test |
| API | FastAPI, 11 read-only endpoints + SPA fallback, DTO allowlists, 22 tests |
| Race Agent | DeepSeek tool-calling over 8 read-only tools, structured JSON logging, 14 tests |
| Frontend | React 19 + Vite, 7 pages. No test framework |
| Deployment | Cloud Run `whylap-demo`, Cloud Build trigger on `main` |
| Monitoring | Agent queries only, as JSON lines to Cloud Logging |

## Data

| Version | What | Where | Note |
|---|---|---|---|
| `raw/v0.2` | 172 races, 2018-2025, 7 tables, 26 MB | `gs://ac215-f1whylap-data` | Verified present 2026-10-28. **Irreplaceable**: FastF1 can no longer rebuild it |
| `processed/v0.2/inrace.parquet` | 23-feature training table, 6.8 MB | same bucket | The only source that can retrain the model |
| `raw/v0.3` | **18 races, 2026** | local only, not yet pushed | Collected 2026-10-28 from OpenF1 + Ergast |
| `processed/v0.3/inrace.parquet` | 20,693 rows, 18 races, 23 drivers | local only | All 23 features present, 0 races excluded |
| `processed/v0.4/inrace.parquet` | **206,875 rows, 187 races, 2018-2026** | local only, not yet pushed | v0.2 and v0.3 merged, plus sectors, speeds, weather, pit lane time and race control counts |
| `data/artifacts/inrace-logreg-v0.2/predictions.parquet` | Frozen demo export, 187,139 rows | DVC | **Only 6 of 23 features — cannot be used to retrain** |

## In progress

Running the model x feature-set grid on the validation season (2024), one model at a time. Splits
are chronological: training pool <= 2023, validation 2024, test 2025-2026 untouched.

Two baselines, which are different in kind and must not be conflated. The **leader baseline** is
the rule "whoever leads now wins": no model, win Brier 0.02799 overall and 0.01110 in the last
quarter of a race, and the floor any model has to clear. The **logistic regression** is the model
already deployed, at 0.02332 and 0.01581 - worse than the leader rule late, which is the gap the
work is aimed at.

Measured so far on validation:

| model | feature set | all win Brier | late win Brier | beats leader baseline late |
|---|---|---|---|---|
| logistic regression | F0 | 0.02332 | 0.01581 | no |
| logistic regression | F0+F1 | 0.02095 | 0.01074 | yes |
| logistic regression | F0+F4 (expanding) | 0.02749 | 0.01982 | no, far worse (ADR-011) |
| conditional logit | F0 | 0.02079 | 0.01499 | no |
| LightGBM | F0 | 0.02125 | 0.01153 | almost |

F1 is the feature set that matters so far, and LightGBM reaches with F0 alone nearly what the
linear model needs F1 to reach. The F4 cells are being re-measured against the windowed
definition from ADR-011; the old ones are tagged `f4-expanding` in W&B.

## Verified this session

```
src/data-collector    48 passed
src/data-processor    43 passed
src/model-trainer    106 passed
ruff check            All checks passed!
```

`export_race_catalog.py` is the one file `ruff format` would still change. It belongs to the
cleanup a teammate has in flight and was deliberately left alone.

Cross-check of the OpenF1 collector against the FastF1 tables in the bucket
(`scripts/compare_sources.py`, three 2025 races):

| check | R1 Melbourne | R8 Monte Carlo | R13 Spa |
|---|---|---|---|
| position agreement | 1.0000 | 0.9916 | 1.0000 |
| lap time p99 delta (excl. lap 1) | 0.000s | 0.000s | 0.000s |
| pit lap jaccard | 1.000 | 0.976 | 1.000 |
| finishing position | 1.0000 | 1.0000 | 1.0000 |
| starting grid | 1.0000 | 1.0000 | 1.0000 |
| compound coverage | 0.9935 | 0.9986 | 1.0000 |
| compound agreement | 0.9305 | 0.9796 | 0.6610 |

2026 collection: 18 championship rounds, 20,693 processed rows, 0 races excluded by the quality
gate. Two races flagged `wet_tyres` (round 5 Montreal, round 16 Kuala Lumpur).

## Blockers and risks

1. **`collect.py` cannot run** without an F1TV subscription (ADR-004). New data comes from OpenF1.
2. **Tyre compound is unreliable on wet races** (ADR-008). Recorded per race in
   `raw/v0.3/collection_quality/`, not silently absorbed.
3. **2026 is a rule-change season** (ADR-009): new power units, active aero, no DRS. A model
   trained on 2018-2025 is predicting a different sport. Expect this to show in any live demo.
4. **No car position data** for any season. The track animation needs it: free from OpenF1 for
   2023 onwards, and only with F1TV for 2018-2022.
5. `raw/v0.3` is **local only**. It is not in the bucket, not in DVC, and not backed up.
6. ~2% of dry-race laps still disagree on compound, symmetrically between slick compounds. Looks
   like a residual off-by-one at some stint boundaries. Not chased.

## MS3 requirement coverage

| Objective | State |
|---|---|
| W&B experiment tracking | ~80% (runs stream per race, grid sweeps, paired tests, metric names collision-proof; no sweep agent, no artifact logging) |
| Vertex AI serverless training | **0%** |
| Vertex AI Pipeline | **0%** |
| Serverless deployment | ~90% (Cloud Run + Cloud Build live; README needs an MS3 section) |
| Production monitoring | ~25% (agent logging only) |
| Working API | ~75% (endpoints and tests exist; needs curl examples, and the processor tests are not in CI) |
| README: MS2 -> MS3 changes | **0%** |
| Evidence screenshots | **~10%** |
| `milestone3` branch | **Does not exist** |

The planned live pipeline (a race finishes, data is collected, training is triggered) is itself
the Vertex AI Pipeline that objective 3 asks for, and it implements the expanding-window
retraining the current single split lacks. Those three needs collapse into one piece of work.

## Next smallest task

Finish the grid for the conditional logit and LightGBM on the feature sets that do not use F4
(`F0`, `F0+F1`), then re-measure the F4 cells against the windowed history from ADR-011.

Still outstanding, and older than any of the modelling work: `raw/v0.3` and `processed/v0.4` are
**local only**. They are one laptop away from being lost, and the same was true of `raw/v0.2`
before the F1TV lockdown made it irreplaceable. Pushing them to the bucket and DVC is deferred to
the weekend by explicit decision, not by oversight.
