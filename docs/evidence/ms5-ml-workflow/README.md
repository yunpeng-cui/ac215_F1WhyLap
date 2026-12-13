# MS5 evidence: ML workflow

The weekly retraining loop as it runs in the cloud, recorded on 2026-12-13. How it works and what
each threshold is: [README, ML workflow](../../../README.md#ml-workflow-retraining-validation-and-thresholds).

| MS5 requirement | Shown by |
|---|---|
| Preprocessing, training and evaluation in one pipeline | [01_weekly_job.log](01_weekly_job.log): the Vertex AI job `whylap-weekly-loop` runs `scripts/weekly_job.py` (collect, process, settle check, retrain, gate) on the image `whylap/retrain:loop` |
| Retraining triggered automatically by new data | the same log: Cloud Scheduler `whylap-retrain-weekly` is `ENABLED` on `0 9 * * MON` (UTC), last ran 2026-12-07, next run 2026-12-14; the job history shows one run every Monday |
| Only models that meet the threshold go forward | [02_gate.json](02_gate.json): the gate of the newest candidate (2026 round 23), threshold 0.05, `"passed": true` |
| The threshold stops a model that misses it | [03_gate_refused_2026-11-30.log](03_gate_refused_2026-11-30.log): on 2026-11-30 the EBM came out 19.1% worse than the served one (limit 5%); the job failed, the served models stayed, nothing was written |
| Retraining triggered automatically by a change to the code | [04_retrain_on_code_change.log](04_retrain_on_code_change.log): GitHub Actions run 49173395857 of `.github/workflows/retrain.yml` on `main` (commit `a7cf05f`, 2026-12-13): trainer tests, the image `retrain:a7cf05f` built, the Vertex AI job `whylap-retrain-code-a7cf05f` succeeded, the gate read, and the weekly schedule's image tag `loop` moved to the new code |
| Both gate rules on that run | [05_gate_code_change.json](05_gate_code_change.json): the `gate.json` of the candidate `candidates/code-a7cf05f/`, as the run printed it: the 5% tripwire passed, the floor against the leader rule passed |

## The gate, on two real runs

Metric: race-weighted win Brier over the 2024 season (lower is better), new model against the served
one. A model may be at most 5% worse.

| Run | Model | Served | New | Change | Verdict |
|---|---|---|---|---|---|
| 2026-12-07 | conditional logit | 0.01834 | 0.01845 | +0.6% | ok |
| 2026-12-07 | LightGBM | 0.02223 | 0.02204 | −0.9% | ok |
| 2026-12-07 | EBM | 0.02147 | 0.02107 | −1.9% | ok: candidate `2026-23` written |
| 2026-11-30 | conditional logit | 0.01834 | 0.01848 | +0.8% | ok |
| 2026-11-30 | LightGBM | 0.02223 | 0.02219 | −0.2% | ok |
| 2026-11-30 | EBM | 0.02147 | 0.02557 | +19.1% | **refused**: nothing published |

## The gate on the code-change run (2026-12-13)

The first run with both rules. Tripwire: no model more than 5% worse than the served one. Floor:
every model strictly better than the leader rule (0.02758 over all laps), and the primary model
also over the closing quarter of the race (leader rule 0.01054).

| Model | Served | New | Change | All laps vs leader rule | Closing quarter |
|---|---|---|---|---|---|
| conditional logit (primary) | 0.01834 | 0.01843 | +0.5% | better | 0.00956, better than 0.01054 |
| LightGBM | 0.02223 | 0.02187 | −1.6% | better | 0.01433 (not part of the rule) |
| EBM | 0.02147 | 0.02150 | +0.1% | better | 0.01452 (not part of the rule) |

Both rules passed, so the candidate was written and `whylap/retrain:loop` now points at `a7cf05f`:
the Monday job trains with that code from then on. A first attempt an hour earlier (run
49171524156) built, retrained and passed the gate, then stopped at the last step because the
GitHub deployer could not move an existing image tag; the missing permission is now part of the
setup steps in [docs/guides/ml-workflow.md](../../guides/ml-workflow.md#5-one-time-setup).

## What the job history also shows

* The two weekly runs in the first table are from before 2026-12-13, when a second rule was added
  to the gate (a floor against the leader rule) together with retraining on a code change. Their
  `gate.json` therefore records the 5% tripwire only. The current rules: [docs/guides/ml-workflow.md](../../guides/ml-workflow.md).

* Candidates in the bucket: 2026 rounds 19, 20, 22 and 23 (`gs://ac215-f1whylap-data/candidates/`).
* The run of 2026-11-23 failed for a different reason: a read timeout on the Ergast calendar API
  (`api.jolpi.ca`, 5 s). Nothing was published that week. The job does not retry that call; the
  next Monday's run picks the race up.
* A candidate is not yet what the site serves. Approving it is a reviewed commit of the model
  pointer and a rebuild of the runner image, both by a person: a deliberate choice
  ([README](../../../README.md#what-is-automatic-and-the-one-step-that-is-not)).

Commands used (the first log starts each one with `$`):

```bash
gcloud scheduler jobs describe whylap-retrain-weekly --location=us-east1
gcloud ai custom-jobs list --region=us-east1 --limit=5
gcloud storage ls gs://ac215-f1whylap-data/candidates/
gcloud storage cat gs://ac215-f1whylap-data/candidates/2026-23/gate.json
gcloud logging read 'resource.type="ml_job" AND resource.labels.job_id="1724681501104144384" AND NOT "provisioning job running framework"' \
  --freshness=30d --limit=25 --order=desc --format="value(timestamp,jsonPayload.message,textPayload)"
gh workflow run retrain --ref main          # start the code-change workflow by hand
gh run view 49173395857 --log               # its log; 04 keeps the retrain, gate and promote steps
```
