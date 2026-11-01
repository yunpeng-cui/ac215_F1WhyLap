# Project status

Last updated: 2026-11-01. MS3 is due 2026-11-12, 22:00 ET, on branch `milestone3`.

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
| Automatic retraining | `race_ready.py` (has the result settled?), `collect_job.py` (race -> training table), `retrain_job.py` (table -> scored bundle), `weekly_job.py` (both, in order). Runs as a Vertex AI custom job; Cloud Scheduler fires it Mondays 09:00 UTC. What it deploys: nothing - it leaves a candidate in the bucket for a person to promote. `deploy/` holds the schedule, `docs/AUTO_RETRAIN.md` the reasoning |

## Data

| Version | What | Where | Note |
|---|---|---|---|
| `raw/v0.2` | 172 races, 2018-2025, 7 tables, 26 MB | `gs://ac215-f1whylap-data` | Verified present 2026-10-28. **Irreplaceable**: FastF1 can no longer rebuild it |
| `processed/v0.2/inrace.parquet` | 23-feature training table, 6.8 MB | same bucket | The only source that can retrain the model |
| `raw/v0.3` | **19 races, 2026** | `gs://ac215-f1whylap-data` | Collected from OpenF1 + Ergast. Round 1 was added 2026-11-01 by `collect_job.py`; the collector had refused it on 2026-10-29 as a 45-row fragment and OpenF1 has since completed it |
| `processed/v0.3/inrace.parquet` | 20,739 rows, 19 races, 23 drivers | same bucket | All 23 features present, 0 races excluded |
| `processed/v0.4/inrace.parquet` | **207,878 rows, 188 races, 2018-2026** | same bucket | v0.2 and v0.3 merged, plus sectors, speeds, weather, pit lane time and race control counts |
| `data/artifacts/inrace-logreg-v0.2/predictions.parquet` | Frozen demo export, 187,139 rows | DVC | **Only 6 of 23 features — cannot be used to retrain** |

## Where the modelling stands

Chronological splits throughout: training pool <= 2023, validation 2024 (24 races), test
2025-2026 never touched. Every evaluated race is predicted by a model trained only on strictly
earlier races.

Two baselines, different in kind. The **leader rule** - whoever leads now wins - is no model at
all: 0.02799 over every lap, 0.01110 in the closing quarter, and the floor anything has to
clear. The **deployed logistic regression** sits at 0.02332 and 0.01581, which is worse than the
leader rule late in a race; that gap is what the work was aimed at.

Selection is on the Brier over every lap. The closing quarter is a gate rather than the ranking:
it is a quarter of the rows and the stretch where the leader rule is strongest, so ranking by it
would mean choosing on the slice most favourable to one comparison.

**Nothing has been shown to beat the conditional logit on F0+F1.**

| model | features | all laps | closing quarter | clears gate |
|---|---|---|---|---|
| conditional logit | F0+F1 | **0.01934** | 0.01068 | yes |
| LightGBM | F0+F1+F2 | 0.01899 | 0.01020 | yes |
| LightGBM | F0+F1 | 0.01963 | 0.00970 | yes |
| LambdaMART | F0+F1 | 0.02062 | 0.01128 | no |
| logistic regression | F0 | 0.02332 | 0.01581 | no |

The LightGBM rows look better and are not. Paired race by race against the conditional logit,
LightGBM with F2 scores t = 0.23 and wins 12 of 24 races overall, 10 of 24 late; both bootstrap
intervals contain zero, and two races - round 16 at +0.0336 against round 14 at -0.0217 - carry
most of the difference and nearly cancel. A better average on fewer than half the races is what
an outlier-driven mean looks like.

Every feature set beyond F1 was measured the same way and none reached significance:

| change | all laps | closing quarter |
|---|---|---|
| F3 added, conditional logit | t +0.96 | t +0.31 |
| F2 added, LightGBM | t +0.82 | t -1.10 |
| F3 added, LightGBM | t +1.21, better on 17 of 24 | t -0.52 |

F3 on LightGBM is the strongest signal of the three and still not significant. F2 costs
late-race accuracy for both models; the conditional logit cannot afford it and fails the gate,
LightGBM can. **The deployed feature set stays F0+F1.**

Candidates tested and their verdicts are in `docs/EXPERIMENTS.md`; the reasons are in ADR-011
(history needs a forgetting window) and ADR-014 (driver identity is not worth carrying).

## In progress

Nothing is running. The overnight queue finished at 01:10 on 2026-10-30 and both expectations
in the previous version of this paragraph turned out to be wrong, which is recorded here rather
than quietly overwritten:

* the EBM was **not** 38% worse. That figure came from a single-fold probe. Refitted at every
  race it scores 0.01876 all-laps and 0.00940 in the closing quarter, which is the best
  configuration on the board, and paired against the best LightGBM the difference is t = -0.00
  over all laps and t = +0.60 late, with every bootstrap interval containing zero.
* the full hierarchical correction layer was worth **less** than the simple one (+0.00010 at
  t = +1.4, against +0.00010 at t = +1.6). Both are negligible. The largest driver effect the
  data supports is a 3.4% change in win odds.

The explanation layer for the three shortlisted models is implemented; see
`docs/INTERPRETABILITY_DESIGN.md` section 6 and `src/model-trainer/explain/`. The time-gated
evidence service and the language model layer are not built.

Replay assets for 2024 are published: tracks for 23 of 24 races, full explanation packs for 18.
The gaps are two separate causes - one race lost to a date join that could not see across UTC
midnight, now fixed, and five races the reproduction check refuses by a margin far too large to
be float noise. `docs/REPLAY_BACKFILL.md` records which races and what is known about each.

## Verified this session

```
src/data-collector     69 passed
src/data-processor     62 passed
src/model-trainer     173 passed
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

Interpretability. The design is in `docs/INTERPRETABILITY_DESIGN.md`, revised after review;
nothing is implemented. The first version decomposes the change in win probability between
adjacent laps into this driver's own output and the rest of the field's, publishes it through
deterministic templates, and puts a prefix-invariance test in CI so the live agent cannot answer
with anything it would not have known at the time.

Still outstanding and older than any of it: `raw/v0.3` and `processed/v0.4` are **local only** -
not in the bucket, not in DVC, not backed up. The same was true of `raw/v0.2` before the F1TV
lockdown made it irreplaceable.
