# Retraining when a race finishes

Design, 2026-10-31. It is written down first because the obvious version of this — "the race
ended, so retrain" — is wrong in a way that would be very hard to notice afterwards, and the
reason is already in our own data.

**Amended 2026-12-13.** §3's closing-quarter rule is now implemented as part of the *floor*
in `retrain_job.py` beside the 5% tripwire - on the primary model only, because the LightGBM and
EBM bundles in service lose to the leader rule late in a race (numbers in `docs/guides/ml-workflow.md`) - and §7's first open question is answered: a change to the
training code starts `.github/workflows/retrain.yml`. The current reference, with every
threshold, is [ml-workflow.md](../guides/ml-workflow.md).

**Amended 2026-11-01: most of it is now built.** The design below is left as written, because it
is the record of the decisions; this section says what of it exists and where the shape changed.

| design | built as | note |
|---|---|---|
| §1 stability check | `scripts/race_ready.py` | two *sources*, not two pulls — see below |
| §5 steps 1-3 | `scripts/collect_job.py` | each step verified, not trusted |
| §5 steps 4-6 | `scripts/retrain_job.py` | fit is `live_runner.fit`, imported (ADR-012) |
| §5 as one run | `scripts/weekly_job.py` | collect, then retrain; `deploy/` holds the schedule |
| §5 step 8, the PR | **not built, on purpose** | see "what replaced step 8" |

**Step 2 of the stability check changed.** The design said: pull the race twice an hour apart and
proceed when they agree. That needs state carried between runs, and one source repeating itself
is consistent rather than correct — a provisional classification served twice is served twice.
`race_ready` compares OpenF1's `session_result` against the Ergast/Jolpica classification
instead: two systems publishing on different schedules, so a stewards' decision that has reached
one and not the other is a visible disagreement, and the check is stateless.

**What replaced step 8.** No pull request, and no GitHub token in the job. The fitted bundle goes
to `gs://ac215-f1whylap-data/candidates/<season>-<round>/` with the `gate.json` that let it
through and the DVC pointers naming the table it was fitted on. What the service serves is named
by `data/artifacts/inrace-live.dvc`, whose md5 only changes in a commit — so promotion is still a
person's edit with a diff, which is what step 8 was protecting, reached without giving a
scheduled job write access to the repository.

**§4's 35 minutes was measured on a laptop.** In the cloud the same fit takes **133 s**
(`n1-standard-4`), and collection adds about 30 s. The EBM still dominates; the laptop was simply
slower than it needs to be.

**§6's two preconditions.** The `cloudbuild.yaml` one is fixed — step 1 is now a bare `dvc pull`
with no path list, so there is one list of what is published instead of two. The
`publish_artifacts.py` one is **not**, and it is the reason the loop stops at a candidate rather
than publishing: a job that published a subset would make the gap permanent and invisible.

## 1. "The race finished" is three different events

| event | when | what it means |
|---|---|---|
| the chequered flag | immediately | the cars stopped |
| the data settles | hours later | late rows have arrived and revisions have stopped |
| the race is usable | after the quality gate | it passed `process_race` and is not excluded |

Training on the first is the mistake. **2024 round 14 is the standing counter-example**: Russell
led the last lap and Hamilton is the recorded winner, because Russell's car was disqualified for
being underweight after the race. A retrain triggered at the flag would have learned that the
car leading at the end does not win — from a race where it did, until the stewards said
otherwise. The label itself changed hours after the flag.

So the trigger is **data stability, not the flag**:

1. the session's `date_end` has passed by a margin (start with 6 hours);
2. pull the race twice, at least an hour apart;
3. proceed only when the two pulls agree on the finishing classification;
4. and only when `process_race` does not exclude it.

Step 3 is cheap and it is the one that catches the DSQ case. Step 4 is the one that catches the
case we actually hit this week: FP1's 43% unmatched drivers. A race that the processor refuses
is not a race to train on, and the pipeline should stop rather than route around its own gate.

## 2. Two different things could be "retrained", and only one of them is safe to automate

**The live bundle — automate this.** `live_explain.fit_all` fits the three models on every race
before the next one. This genuinely has to be redone before each race, and redoing it changes
nothing about what we are allowed to claim: a model fitted on earlier races and used to predict
a later one is the expanding window, which is the protocol (ADR-015).

**The replay artifacts and the evaluation period — do not automate this.** Extending the
backtest to cover a newly finished race means *evaluating* on it. The moment a 2025-2026 score
is looked at and acted on, those seasons stop being an unbiased estimate of anything. That is a
decision about what we may claim, and it belongs to a person. An automated job that quietly
widened the evaluation set would destroy the one thing we have been careful about all week, and
would leave no trace that it had.

The distinction in one line: **automating the fit is fine; automating what we measure ourselves
against is not.**

## 3. The gate before anything is published

A newly fitted bundle is scored on the **unchanged** validation period (2024, 24 races) and
compared with the bundle it would replace. A new race does not change that period, so this is a
clean regression test: the same races, the same metric, one more race of training data.

```
primary      win Brier over all laps, race-equal-weighted
gate         closing quarter (75-100%) must still beat the leader rule
regression   refuse to publish if all-laps Brier worsens by more than 5% relative
```

The threshold is a tripwire for a broken pipeline, not a model-selection rule. One extra race
out of ~190 should move the validation score very little; a large move means something upstream
broke — a bad join, a changed column, a corrupted parquet — and the right response is to stop
and tell a person, not to pick the better of the two.

On failure: keep the current bundle, write the comparison, open an issue. Never fall back
silently, for the reason the live runner already records — a silent degradation is worse than a
crash, because a crash gets looked at.

## 4. What it costs

Measured on this machine, 2026-10-30:

| step | time |
|---|---|
| `fit_all` — three models, two targets, 206,875 rows | **34 min** (EBM is nearly all of it) |
| full validation backtest, EBM, 24 races, refit each race | **91 min** |
| condlogit or LightGBM equivalents | minutes |

So the live refit is ~35 minutes per race, about 24 times a season. That is nothing in money and
far too long to sit inside a deploy. It is a job, not a build step.

The EBM dominates both numbers. If this ever needs to be faster, the lever is `outer_bags` and
`max_rounds`, both already turned down from the library defaults — and any change to them is a
change to the fitted model, so it goes through the same gate as anything else.

## 5. Shape of the job

```
Cloud Scheduler (weekly, Monday)
  -> Cloud Run Job
       1. collect new sessions                     (existing collector)
       2. process                                  (existing processor; may exclude)
       3. stability check: two pulls agree?         <- new
       4. fit_all on everything earlier             (live_explain)
       5. score on 2024 validation, compare          <- the gate
       6. write release.json with hashes             (existing script)
       7. push artifacts to the bucket via DVC
       8. open a pull request                        <- not a push to main
```

**Step 8 is deliberate.** These artifacts decide what the product tells a viewer. A job that
pushed them straight to main would be a robot changing the published claims of the system with
nobody in the loop. A PR costs one click and leaves a record of what changed and why.

Everything the PR needs in order to be reviewable is already in `release.json`: the
configuration, the training cut, the data version, a sha256 for every file, and the verification
counts. The diff of that one file *is* the review.

## 6. What has to exist first

This design assumes two things that are not true yet, both from `docs/` deployment notes:

* **`publish_artifacts.py` covers one in-race model.** We have three, plus `release.json`, plus
  the live bundle, plus the explanation files — and the explanations currently live outside the
  repository entirely (`WHYLAP_EXPLANATION_ROOT`). Until publishing covers all of them, an
  automated job would publish a subset and the cloud would keep serving the old model with no
  error anywhere.
* **`cloudbuild.yaml` restores two hard-coded `.dvc` paths**, neither of which is one of the
  three. It should read `release.json` instead. Two lists of "which models are published" is how
  this week's four-way drift started.

Neither is hard. Both have to come before automation, because automating a publish that only
covers part of the artifact set makes the gap permanent and invisible.

## 7. Open questions

* **Who re-runs the replay artifacts, and when?** They are per-race-retrained backtests over
  2024 and do not change when a 2026 race finishes. They only need rebuilding when the model
  configuration or the feature code changes — which is a code event, not a race event, and
  probably belongs in CI on a change to `src/model-trainer/`.
* **Sprint weekends** have two sessions that produce a classification. The round numbering and
  "the race before this one" both need checking against a sprint weekend before this runs
  unattended.
* **A race that is excluded** should not silently vanish. The job should record that it skipped
  one and why, or a season could quietly train on twenty races while everyone believes it
  trained on twenty-four.
