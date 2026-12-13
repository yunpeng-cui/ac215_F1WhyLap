# ML workflow: preprocess, train, evaluate, gate, deploy

One page for the production ML workflow: what runs, what starts it, and the metrics and
thresholds a model must meet before it can be deployed. The longer design record is
[AUTO_RETRAIN.md](../design/AUTO_RETRAIN.md); this page is the reference for how it works today.

## 1. The pipeline

```
           new data (weekly)                          code change (push to main)
  Cloud Scheduler whylap-retrain-weekly       .github/workflows/retrain.yml
  Mon 09:00 UTC, image retrain:loop           tests -> build retrain:<sha> (Cloud Build)
                 |                                         |
                 +-------------> Vertex AI custom job <----+
                                 scripts/weekly_job.py  (n1-standard-4)
                                          |
   1 collect        collect_job.py        OpenF1 + Jolpica, newest finished races, oldest first
   2 preprocess     process_inrace.py     clean each race; a race that fails a data rule is excluded
   3 settle check   race_ready.py         >= 6 h after the flag, two sources agree on the result
   4 train          retrain_job.py        live_runner.fit: condlogit, LightGBM, EBM on every race before the next
   5 evaluate       retrain_job.py        score on the fixed 2024 period (24 races)
   6 gate           retrain_job.py        G1 tripwire + G2 floor (below); fail = nothing published
   7 candidate      gs://ac215-f1whylap-data/candidates/<name>/   bundle + gate.json + DVC pointers
                                          |
           code change only: gate passed -> image re-tagged retrain:loop (the schedule now runs it)
                                          |
   8 promote        a reviewed commit to data/artifacts/inrace-live.dvc     (a person, on purpose)
   9 deploy         .github/workflows/tests.yml -> deploy.yml -> cloudbuild.yaml
                    G3 serving checks run in the build; fail = no image, no deploy
                    -> Cloud Run and/or GKE, then verified (rollout, served image)
```

The fit in step 4 is the same function the live runner uses (`live_runner.fit`), so a model
trained in the cloud and one trained on a laptop are the same artifact from the same code.

## 2. What triggers what

| trigger | what runs | outcome |
|---|---|---|
| a race weekend ends (weekly schedule) | steps 1-7 on image `retrain:loop` | candidate `candidates/<season>-<round>/`, or "nothing to do" when no new settled race |
| push to `main` touching the trainer, processor, retrain scripts or `Dockerfile.retrain` | `retrain.yml`: trainer tests, build `retrain:<sha>`, steps 1-7 with `--refit` | candidate `candidates/code-<sha>/`; if its gate passed, `loop` moves to `<sha>` |
| push to `main`, any change | `tests.yml` then `deploy.yml` | new serving image, deployed only if G3 passes |
| `workflow_dispatch` on either workflow | the same, by hand | the same |

`--refit` exists because a code change makes refitting on the *same* data meaningful; without it
the job would correctly say "already trained on this cut" and do nothing.

## 3. Metrics and thresholds

All in-race metrics are **win Brier score, race-equal-weighted** (mean squared error of the win
probability, averaged within a race and then across races, so a long race does not count for
more). Lower is better. The naive baselines are the ones the whole project is measured against:
**pole position wins** before the race, **the current leader wins** during it.

### G0: data gates (before training)

| rule | threshold | where | on failure |
|---|---|---|---|
| race has settled | >= 6 h since the flag, OpenF1 and Jolpica classifications agree | `scripts/race_ready.py` (`SETTLE_HOURS`) | not trained on this week, offered again next week |
| distance actually raced | leader completed >= 25% of scheduled laps | `process_inrace.py` (`MIN_DISTANCE_SHARE`) | race excluded, reason in `race_quality.parquet` |
| racing under green | >= 5 green laps | `MIN_GREEN_LAPS` | excluded |
| laps match the classification | <= 10% of lap rows with an unknown car | `MAX_UNMATCHED_SHARE` | excluded |
| tyre data present | <= 25% of lap rows missing stint data | `MAX_TYRE_MISSING_SHARE` | excluded |
| the race to train on is in the table | `--require-race` present | `retrain_job.py` | job fails; nothing fitted |

### G1 + G2: the retrain gate (before a candidate is published)

Scored on the **fixed** 2024 season (24 races). The period is not a parameter, and the job never
widens it: evaluating on 2025-2026 is a decision about what the project may claim, made by a person.

| gate | metric | threshold | why this value |
|---|---|---|---|
| **G1 tripwire** (relative) | all-laps win Brier, each model, new vs incumbent | worsens by **<= 5%** relative (`REGRESSION = 0.05`) | one race added to ~190 should move it far less; a larger move means a broken join, column or file upstream |
| **G2a floor** (absolute) | all-laps win Brier, each model | **strictly below the leader rule's** | a model that cannot beat "P1 wins" tells a viewer nothing the timing screen doesn't |
| **G2b floor** (absolute) | closing-quarter (`RaceProgress > 0.75`) win Brier, primary model (`condlogit`) | **strictly below the leader rule's** on the same laps | the late-race gate the sweep selected the configuration with, applied to the model whose number the product shows |

G2b is on the primary model only, on evidence. On the bundle in service (measured 2026-12-13 on
the 2024 period) LightGBM and EBM lose to the leader rule in the closing quarter even in-sample,
while all three beat it over all laps; they are shown beside the primary model for comparison:

| model | all laps | closing quarter |
|---|---|---|
| leader rule | 0.02758 | 0.01054 |
| **condlogit** (primary) | **0.01834** | **0.00952** |
| LightGBM | 0.02223 | 0.01457 |
| EBM | 0.02147 | 0.01728 |

G1 and G2 must both pass. On failure the job exits non-zero, nothing is
uploaded, the incumbent stays, and the failure is an ERROR line in Cloud Logging. `gate.json` next
to every candidate records both rules, each model's numbers and the verdict.

Read honestly: both scores are **in-sample** (2024 is in the training window of every bundle
fitted after it), so they are optimistic. G1 is a tripwire for a broken pipeline and G2 is a
minimum, not estimates of performance. The out-of-sample numbers are the expanding-window
backtests in [model-report.md](../modeling/model-report.md) and [EXPERIMENTS.md](../modeling/EXPERIMENTS.md).

### G3: serving checks (before an image is deployed)

Run by `src/api-service/checks.py` on every served artifact, asserted by
`test_checks_endpoint_runs_data_and_model_checks` in step 2 of `cloudbuild.yaml`. A failure stops
the build, so no image is pushed and nothing is deployed. The same checks run again at API start
and are exposed at `/api/checks`.

| check | threshold | constant |
|---|---|---|
| each model beats its naive baseline on its held-out races | win Brier < baseline win Brier (pole for pre-race, leader for in-race) | - |
| the artifact is the one that was evaluated | recomputed win Brier within **0.002** of `metrics.json` | `BRIER_TOLERANCE` |
| probabilities are coherent | each lap's win probabilities sum to 1 +- **0.15** | `LAP_SUM_TOLERANCE` |
| P(win) <= P(podium) | violations beyond 0.01 on at most **5%** of rows | `WIN_ABOVE_PODIUM_LIMIT` |
| key columns present | <= **5%** missing | `NULL_SHARE_LIMIT` |
| the file is the published one | sha256 and row count match the manifest | - |

## 4. Why promotion to serving stays a commit

A candidate that passed G1 and G2 is not served automatically. What the service serves is named by
`data/artifacts/inrace-live.dvc`, and changing it is a commit someone reviews; the diff of the
candidate's `gate.json` and `release.json` is the review. The commit then goes through G3 like any
other. So every deployed model has passed a data gate, the retrain gate, a person, and the serving
checks, and no scheduled job holds write access to the repository.

One more manual step follows for race days: the live runner's image carries that pointer, so it
uses the promoted bundle once the image is rebuilt (`cloudbuild.retrain.yaml`, tag `live-auto`;
[deploy/LIVE_AUTOMATION_SETUP.md](../../deploy/LIVE_AUTOMATION_SETUP.md), step 4).

## 5. One-time setup

The weekly schedule is already live (`deploy/README.md`). The code-change trigger was switched on
on 2026-12-13 with the steps below; its first full run is recorded in
[docs/evidence/ms5-ml-workflow](../evidence/ms5-ml-workflow/README.md). In a new project it needs, once:

```bash
PROJECT=ac215-f1whylap; REGION=us-east1
DEPLOY_SA=whylap-gh-deployer@$PROJECT.iam.gserviceaccount.com

# 1. A Cloud Build trigger for the training image, like the existing whylap-k8s one: GitHub,
#    a branch pattern no branch has, so it only runs when started by name. It builds as the
#    account whylap-main-deploy already builds as (it can push to the `whylap` image repository,
#    and the GitHub deployer may already act as it).
BUILD_AS=$(gcloud builds triggers describe whylap-main-deploy --region $REGION --format='value(serviceAccount)')
gcloud builds triggers create github --name whylap-retrain --region $REGION \
  --repo-owner yunpeng-cui --repo-name ac215_F1WhyLap \
  --branch-pattern '^only-started-by-github-actions$' --build-config cloudbuild.retrain.yaml \
  --service-account "$BUILD_AS"

# 2. Let the GitHub deployer start Vertex jobs, read candidates, and move the `loop` tag.
for role in roles/aiplatform.user roles/artifactregistry.writer; do
  gcloud projects add-iam-policy-binding $PROJECT --member serviceAccount:$DEPLOY_SA --role $role --condition=None
done
gcloud storage buckets add-iam-policy-binding gs://ac215-f1whylap-data \
  --member serviceAccount:$DEPLOY_SA --role roles/storage.objectViewer
# Moving `loop` deletes the old tag first, which `writer` may not do. On the one repository only:
gcloud artifacts repositories add-iam-policy-binding whylap --location $REGION \
  --member serviceAccount:$DEPLOY_SA --role roles/artifactregistry.repoAdmin
```

3. Repository variable `WHYLAP_RETRAIN_ON_CODE=true` (`gh variable set WHYLAP_RETRAIN_ON_CODE --body true`,
   or Settings -> Secrets and variables -> Actions -> Variables). Optional: `GCP_RETRAIN_SERVICE_ACCOUNT`, the identity the Vertex job runs
   as (the weekly job uses the default; set this if the deployer must `actAs` a specific one, and
   grant it `roles/iam.serviceAccountUser` on that account).

Without step 3, `retrain.yml` runs the trainer tests and reports "NOT SET UP"; setting the variable
to anything but `true` switches the trigger off again.
To run it without a code change: `gh workflow run retrain --ref main`.

## 6. Where to look

| what | where |
|---|---|
| gate code and its tests | `scripts/retrain_job.py`, `src/model-trainer/tests/test_retrain_gate.py` |
| weekly loop | `scripts/weekly_job.py`, `deploy/weekly-retrain.json` |
| code-change loop | `.github/workflows/retrain.yml` |
| serving checks | `src/api-service/checks.py`, `cloudbuild.yaml` step 2 |
| a candidate's verdict | `gs://ac215-f1whylap-data/candidates/<name>/gate.json` |
| run logs | Cloud Logging, `jsonPayload.event="gate_done"` |
