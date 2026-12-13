# Race-day automation: one-time Google Cloud setup

After this, nobody has to start or stop anything on a race weekend:

```
Mondays 10:00 UTC  Cloud Scheduler  whylap-live-planner-weekly
                   -> Cloud Run Job whylap-live-planner      reads the F1 calendar (one OpenF1 request)
                   -> Cloud Tasks queue whylap-live          three timers per Grand Prix:

start - 45 min     race-<key>-<start>      Cloud Run Job whylap-live-runner -> live_runner.py auto
                                           ... follows the race, stops 10 min after the chequered flag,
                                           then starts the trigger with _ACTION=down -> make k8s-down
start - 40 min     k8s-up-<key>-<start>    Cloud Build trigger whylap-k8s  -> make k8s-up (ready ~30 min before)
start + 5 h        k8s-down-<key>-<start>  backstop: make k8s-down again (does nothing if already down)
```

Grands Prix only - no Sprints, qualifying or practice. Design and reasons: `docs/guides/LIVE_AUTOMATION.md`.

> **Since MS5 (2026-12-11): the two cluster timers are off.** `apply` now sets up the first timer
> only (the live runner). The planner does not set `k8s-up` / `k8s-down`, and the runner does not
> start `make k8s-down` when it stops: the cluster is started and stopped by a person, and one that
> is up shows the live race because its pods read the same bucket folder (step 7 below stays as it
> is). In the steps below, leave `WHYLAP_K8S_TRIGGER` and `WHYLAP_K8S_TRIGGER_REGION` out of steps 5
> and 8, or run the script, which does. To get the behaviour drawn above back:
> `CLUSTER_TIMERS=1 bash deploy/live_automation_setup.sh apply`. Steps 3 and 6 are unchanged: the
> trigger `whylap-k8s` is now what the deploy after a merge uses
> ([K8S_CD_SETUP.md](K8S_CD_SETUP.md)).

**Who:** someone with **Owner** on `ac215-f1whylap` (or Project IAM Admin plus admin on Cloud Run,
Cloud Tasks, Cloud Scheduler, Cloud Build and Service Accounts). **How long:** about an hour.
**Claude has no access to any of this**; every command below is run by a person.

**Done on 2026-11-29** (Jeff, project Owner), with the script below. The steps that follow are what
the script runs, kept as the reference and for the undo commands. Four things in the first version
of this guide were wrong and are corrected here: the trigger's region (step 6), a missing read
role for the builder account (step 3), the image in `cloudbuild.k8s.yaml`, and the test commands
(step 10).

```bash
bash deploy/live_automation_setup.sh preflight   # read only: what exists today
bash deploy/live_automation_setup.sh apply       # steps 1 to 9, safe to run again
bash deploy/live_automation_setup.sh test        # step 10 a and c, plus a planner dry run (about 25 min)
bash deploy/live_automation_setup.sh logs        # save the last build and planner logs to logs/live-automation/
```

Check your roles first (put in your own email; the answer stays on your machine):

```bash
gcloud projects get-iam-policy ac215-f1whylap --flatten=bindings \
  --filter="bindings.members:user:YOUR_EMAIL" --format="value(bindings.role)"
```

## Before you start

```bash
gcloud auth login                       # your normal Google login; nothing new
gcloud config set project ac215-f1whylap

PROJECT=ac215-f1whylap
REGION=us-east1
PROJECT_NUMBER=$(gcloud projects describe $PROJECT --format='value(projectNumber)')
AUTO_SA=whylap-live-auto@$PROJECT.iam.gserviceaccount.com
BUILD_SA=whylap-k8s-builder@$PROJECT.iam.gserviceaccount.com
IMAGE=$REGION-docker.pkg.dev/$PROJECT/whylap/retrain:live-auto
```

**Save the runner job's current settings first.** This is the undo for step 5. The file contains
the OpenF1 username and password: keep it on your machine, never commit it, delete it once the
automation has worked for a race.

```bash
gcloud run jobs describe whylap-live-runner --region $REGION --format export > runner-before.yaml
RUNNER_SA=$(gcloud run jobs describe whylap-live-runner --region $REGION \
  --format='value(spec.template.spec.template.spec.serviceAccountName)')
echo "runner runs as: ${RUNNER_SA:-the default compute account}"
# If that printed nothing, the job uses the default compute account:
RUNNER_SA=${RUNNER_SA:-$PROJECT_NUMBER-compute@developer.gserviceaccount.com}
```

## The steps

Each step says what it costs, what access it creates, and how to undo it. Costs are list prices
for `us-east1`, rounded.

### 1. Turn on the APIs

```bash
gcloud services enable cloudtasks.googleapis.com cloudscheduler.googleapis.com \
  run.googleapis.com cloudbuild.googleapis.com container.googleapis.com
```

- **Cost:** $0. Turning an API on costs nothing; only use is billed.
- **Access created:** none.
- **Undo:** `gcloud services disable cloudtasks.googleapis.com` (only Cloud Tasks is new; the
  others are already used by the project).

### 2. The timer queue

```bash
gcloud tasks queues create whylap-live --location $REGION \
  --max-attempts=3 --min-backoff=60s --max-concurrent-dispatches=5
```

- **Cost:** $0. The first million operations a month are free; this uses about 15.
- **Access created:** none.
- **Retries:** a timer whose call fails is retried twice, a minute apart. A retried runner start
  cannot create a second runner: the second one finds the lock and exits.
- **Undo:** `gcloud tasks queues delete whylap-live --location $REGION`

### 3. The robot accounts and what they may do

Two new service accounts, so each can do only its own job.

```bash
gcloud iam service-accounts create whylap-live-auto --display-name "WhyLap race-day timers"
gcloud iam service-accounts create whylap-k8s-builder --display-name "WhyLap make k8s-up/down"

# whylap-live-auto: create timers, have them act as itself, start the runner, start the k8s build
gcloud tasks queues add-iam-policy-binding whylap-live --location $REGION \
  --member serviceAccount:$AUTO_SA --role roles/cloudtasks.enqueuer
gcloud iam service-accounts add-iam-policy-binding $AUTO_SA \
  --member serviceAccount:$AUTO_SA --role roles/iam.serviceAccountUser
gcloud run jobs add-iam-policy-binding whylap-live-runner --region $REGION \
  --member serviceAccount:$AUTO_SA --role roles/run.jobsExecutorWithOverrides
gcloud projects add-iam-policy-binding $PROJECT \
  --member serviceAccount:$AUTO_SA --role roles/cloudbuild.builds.editor --condition=None
gcloud iam service-accounts add-iam-policy-binding $BUILD_SA \
  --member serviceAccount:$AUTO_SA --role roles/iam.serviceAccountUser

# The runner keeps its own identity; it gets the same timer and build rights, because it re-arms a
# moved race and takes the cluster down when it stops
gcloud tasks queues add-iam-policy-binding whylap-live --location $REGION \
  --member serviceAccount:$RUNNER_SA --role roles/cloudtasks.enqueuer
gcloud tasks queues add-iam-policy-binding whylap-live --location $REGION \
  --member serviceAccount:$RUNNER_SA --role roles/cloudtasks.taskDeleter
gcloud iam service-accounts add-iam-policy-binding $AUTO_SA \
  --member serviceAccount:$RUNNER_SA --role roles/iam.serviceAccountUser
gcloud projects add-iam-policy-binding $PROJECT \
  --member serviceAccount:$RUNNER_SA --role roles/cloudbuild.builds.editor --condition=None
gcloud iam service-accounts add-iam-policy-binding $BUILD_SA \
  --member serviceAccount:$RUNNER_SA --role roles/iam.serviceAccountUser

# whylap-k8s-builder: what `make k8s-up/down` needs, the same as a person running it today
gcloud projects add-iam-policy-binding $PROJECT \
  --member serviceAccount:$BUILD_SA --role roles/container.admin --condition=None
gcloud projects add-iam-policy-binding $PROJECT \
  --member serviceAccount:$BUILD_SA --role roles/run.viewer --condition=None
gcloud projects add-iam-policy-binding $PROJECT \
  --member serviceAccount:$BUILD_SA --role roles/compute.viewer --condition=None
gcloud projects add-iam-policy-binding $PROJECT \
  --member serviceAccount:$BUILD_SA --role roles/logging.logWriter --condition=None
gcloud storage buckets add-iam-policy-binding gs://ac215-f1whylap-pulumi-state \
  --member serviceAccount:$BUILD_SA --role roles/storage.objectAdmin
gcloud iam service-accounts add-iam-policy-binding $PROJECT_NUMBER-compute@developer.gserviceaccount.com \
  --member serviceAccount:$BUILD_SA --role roles/iam.serviceAccountUser
```

- **Cost:** $0.
- **Access created, in plain words:**
  - `whylap-live-auto` can create timers in one queue, start the runner job, and start Cloud
    Builds. It cannot read data or change anything else.
  - The runner's existing account gets the same two abilities (timers and builds), and may
    delete timers in that one queue: when a race has moved later it cancels the cluster timers
    set for the old time.
  - `whylap-k8s-builder` can **create and delete GKE clusters** in the project (`container.admin`),
    read the Cloud Run service's settings (Pulumi copies the demo password and API keys from it,
    exactly as `make k8s-up` does from a laptop), read (not change) Compute Engine, and write the
    Pulumi state bucket. The Compute read role is needed because Pulumi checks the machines'
    instance groups after creating them; without it the first build stopped with
    `Required 'compute.instanceGroupManagers.list' permission`. This is the
    most powerful new permission. It is only used by the `whylap-k8s` trigger.
- **Undo:** the same commands with `remove-iam-policy-binding` in place of `add-iam-policy-binding`,
  then `gcloud iam service-accounts delete $AUTO_SA` and `gcloud iam service-accounts delete $BUILD_SA`.

### 4. Build the runner image with the new code

After the patch is merged to `main` (or from your branch, to test first):

```bash
gcloud builds submit --config cloudbuild.retrain.yaml --ignore-file .gcloudignore.retrain \
  --substitutions=_TAG=live-auto,_COMMIT=$(git rev-parse HEAD)
```

- **Cost:** a few cents (one Cloud Build run, about 5 minutes).
- **Access created:** none. The new tag `live-auto` sits beside `loop`, so the Monday retrain
  (`deploy/weekly-retrain.json`, tag `loop`) is not touched.
- **Undo:** `gcloud artifacts docker tags delete $IMAGE`

### 5. Point the runner job at `auto`

`PLACEHOLDER`: check two values against `runner-before.yaml` before running this:
the image the job uses today (it should be a `retrain` image; if it is not, tell Claude), and
the CPU and memory (`resources.limits`), which this command leaves as they are.

```bash
# Do step 6 first: it prints this ID.
K8S_TRIGGER_ID=PLACEHOLDER_FROM_STEP_6

gcloud run jobs update whylap-live-runner --region $REGION \
  --image $IMAGE \
  --command sh,scripts/live_job.sh --args="" \
  --task-timeout 5h --max-retries 0 \
  --update-env-vars WHYLAP_GCP_PROJECT=$PROJECT,WHYLAP_K8S_TRIGGER=$K8S_TRIGGER_ID,WHYLAP_K8S_TRIGGER_REGION=$REGION
```

- **Cost:** $0 to change. On race day the runner costs what it costs today per hour; it now stops
  by itself about 10 minutes after the flag, and can never run longer than 5 hours.
- **Access created:** none (it keeps its own identity and its existing OpenF1 variables;
  `--update-env-vars` adds three and changes no others). `--args=""` clears any arguments the old
  command had, so they are not handed to the new script.
- **What changes:** an execution started by hand now runs `auto` for the session in
  `WHYLAP_SESSION_KEY`. To run the old way, pass arguments:
  `gcloud run jobs execute whylap-live-runner --region $REGION --update-env-vars WHYLAP_SESSION_KEY=<key>`
  (automatic) or `--args run,--entry,/live-share/config/<key>_entry.json` (the old manual run).
- **Undo:** `gcloud run jobs replace runner-before.yaml --region $REGION`

### 6. The `whylap-k8s` Cloud Build trigger

It runs `cloudbuild.k8s.yaml` from `main`, which is `make k8s-up` or `make k8s-down`. It needs the
GitHub connection the existing deploy trigger already uses. See where that trigger lives:

```bash
gcloud builds triggers list --region $REGION --format="table(name,id,github.owner,github.name,repositoryEventConfig.repository)"
```

The trigger must live in the region where the repository is connected to Cloud Build. For this
project that is `us-east1` (where `whylap-main-deploy` is; list it with `--region us-east1`). A
trigger made in the default `global` location is created without complaint and then fails every
run with `Couldn't read commit`. That is what the first version of this step did.

It is a GitHub trigger, like `whylap-main-deploy`, with a branch pattern no branch has: a push
never starts it, and it runs only when a timer, the runner or a person asks.

```bash
gcloud builds triggers create github --name whylap-k8s --region $REGION \
  --repo-owner yunpeng-cui --repo-name ac215_F1WhyLap \
  --branch-pattern '^only-run-by-hand-or-by-timer$' \
  --build-config cloudbuild.k8s.yaml --substitutions _ACTION=up \
  --service-account projects/$PROJECT/serviceAccounts/$BUILD_SA
K8S_TRIGGER_ID=$(gcloud builds triggers describe whylap-k8s --region $REGION --format='value(id)')
echo $K8S_TRIGGER_ID       # put this in step 5 and step 8
```

- **Cost:** $0 to create. Each run is about 10 minutes of build time: Cloud Build's free
  allowance (2,500 build-minutes a month on the default machine) covers every race.
- **Access created:** the trigger acts as `whylap-k8s-builder` (step 3).
- **Note:** the trigger builds `main`. Until the patch is merged there, test with
  `--branch='MS4--CI-&-Live'` (step 10).
- **Undo:** `gcloud builds triggers delete whylap-k8s --region $REGION`

### 7. Let the GKE pods read the live race files

```bash
gcloud storage buckets add-iam-policy-binding gs://ac215-f1whylap-data \
  --member "principal://iam.googleapis.com/projects/$PROJECT_NUMBER/locations/global/workloadIdentityPools/$PROJECT.svc.id.goog/subject/ns/whylap/sa/whylap-app" \
  --role roles/storage.objectViewer
```

- **Cost:** $0.
- **Access created:** pods running as the Kubernetes account `whylap-app` in namespace `whylap`
  (only the app, `k8s/serviceaccount.yaml`) can **read** the data bucket. They mount only its
  `live/` folder, but the permission is read access to the whole bucket. They cannot write.
- **If gcloud says the pool does not exist:** run `make k8s-up` once (step 10) so GKE creates it,
  then run this again. The first `k8s-up` will wait on the app's pods until this is granted.
- **Undo:** the same command with `remove-iam-policy-binding`.

### 8. The weekly planner job

```bash
gcloud run jobs create whylap-live-planner --region $REGION \
  --image $IMAGE --command python --args scripts/live_planner.py \
  --service-account $AUTO_SA --cpu 1 --memory 512Mi --task-timeout 10m --max-retries 1 \
  --set-env-vars WHYLAP_GCP_PROJECT=$PROJECT,WHYLAP_K8S_TRIGGER=$K8S_TRIGGER_ID,WHYLAP_K8S_TRIGGER_REGION=$REGION
gcloud run jobs add-iam-policy-binding whylap-live-planner --region $REGION \
  --member serviceAccount:$AUTO_SA --role roles/run.invoker
```

- **Cost:** about 20 seconds of 1 vCPU a week, inside the free tier.
- **Access created:** none beyond step 3. It needs **no OpenF1 login**: on Monday no session is
  live, and OpenF1's calendar is public outside live windows.
- **Data:** one request a week to OpenF1's public session list.
- **Undo:** `gcloud run jobs delete whylap-live-planner --region $REGION`

### 9. Every Monday at 10:00 UTC

```bash
gcloud scheduler jobs create http whylap-live-planner-weekly --location $REGION \
  --schedule "0 10 * * MON" --time-zone UTC \
  --uri "https://run.googleapis.com/v2/projects/$PROJECT/locations/$REGION/jobs/whylap-live-planner:run" \
  --http-method POST --oauth-service-account-email $AUTO_SA
```

- **Cost:** $0 while the billing account has 3 or fewer Scheduler jobs (the retrain one is 1),
  otherwise $0.10 a month.
- **Undo / off switch:** `make live-auto-off` pauses it (nothing starts after that; the manual
  commands still work), `make live-auto-on` resumes it, and
  `gcloud scheduler jobs delete whylap-live-planner-weekly --location $REGION` removes it.

### 10. Test it, without waiting for a race

```bash
# a. The cluster comes up through Cloud Build, with the live folder mounted (about 10 min, ~$0.15)
gcloud builds triggers run whylap-k8s --region $REGION --branch='MS4--CI-&-Live' --substitutions=_ACTION=up
#    then compare the two sites' live status (since MS5 the GKE address is fixed and HTTPS):
curl -s https://whylap.endpoints.ac215-f1whylap.cloud.goog/api/live/status ; echo
#    It should name the same latest session as the Cloud Run site's /api/live/status.

# b. A rehearsal through the real job, written to the bucket (labelled "Rehearsal" on the page;
#    needs an entry list for that past race in the bucket's config/ folder, see LIVE_CLOUD.md)
gcloud run jobs execute whylap-live-runner --region $REGION \
  --args run,--entry,/live-share/config/9636_entry.json,--replay,--speed,20,--max-ticks,40

# c. The cluster goes away again
gcloud builds triggers run whylap-k8s --region $REGION --branch='MS4--CI-&-Live' --substitutions=_ACTION=down

# d. The planner sets timers (after the patch is merged and step 4 is rebuilt from main)
make live-plan-now
gcloud tasks list --queue whylap-live --location $REGION
```

- **Cost:** about $0.50 for the whole test, mostly the cluster for an hour.
- **Undo:** `gcloud tasks delete <task-name> --queue whylap-live --location $REGION` removes a
  timer you did not want; `make k8s-down` from a laptop if a test cluster is left up.

## What it costs, all together

| | Approx. cost |
|---|---|
| Setup (steps 1-9) | $0, plus a few cents for the image build |
| A race | about $0.45 for the cluster (about 3.5 hours) + the runner as today, about $0.40 at 2 vCPU / 4 GiB |
| A season of 24 races | about $20 |
| Timers, planner, scheduler | about $0 |
| Forgotten cluster, for comparison | $3 to $5 a day - which the backstop timer now prevents |

## What leaves Google Cloud

Nothing new. The runner makes the same OpenF1 and Ergast (Jolpica) requests as the manual race day
does today, with the same OpenF1 login, and the planner makes one public calendar request a week.
Since MS5 the GKE site is HTTPS on a fixed name (docs/guides/kubernetes.md); until then it was plain HTTP.

## When something goes wrong on race day

| Symptom | Where to look | What to do |
|---|---|---|
| No timers for the race | `gcloud tasks list --queue whylap-live --location us-east1`; planner logs in Cloud Run | `make live-plan-now`, or start by hand as before |
| Runner exited saying "no scheduled lap count" | runner logs | add the circuit to `deploy/race_laps.json`, or put a hand-built entry list in `gs://ac215-f1whylap-data/config/`, then `gcloud run jobs execute whylap-live-runner --region us-east1 --update-env-vars WHYLAP_SESSION_KEY=<key>` |
| Wrong grid (a penalty) | the `[auto] entry list` log line says where the grid came from | before the timer: write `gs://.../config/<key>_grid.txt` as `VER=1,NOR=2,...`; after: delete `config/<key>_entry.json` and start the runner again |
| `k8s-up` build failed with a Pulumi lock error | Cloud Build history | another up/down is running; wait, or `pulumi cancel` from a laptop (`docs/guides/kubernetes.md`) |
| Cluster still up after the race | `gcloud container clusters list` | `make k8s-down`; the backstop timer also fires at start + 5 h |
