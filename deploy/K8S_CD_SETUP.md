# Continuous deployment and the fixed HTTPS name: one-time Google Cloud setup

After this, a merge to `main` is deployed by GitHub Actions to every platform that is on, and the
GKE site has one address that never changes:

```
merge to main
  -> GitHub Actions `tests` (tests.yml)            every test job has to pass
  -> GitHub Actions `deploy` (deploy.yml)          signs in to Google Cloud without a stored key
       -> Cloud Build whylap-main-deploy            image demo:<commit> and demo:release
            -> Cloud Run, if the site is on         (make cloudrun-on / cloudrun-off)
       -> Cloud Build whylap-k8s, _ACTION=deploy    make k8s-deploy -> pulumi up
            -> GKE, if a cluster is running         (make k8s-up / k8s-down)
       -> checks from the runner                    kubectl rollout status, pods, image

GKE site:  https://whylap.endpoints.ac215-f1whylap.cloud.goog   (the same after every k8s-up)
```

How it works and why: [docs/guides/deployment.md](../docs/guides/deployment.md) and [docs/guides/kubernetes.md](../docs/guides/kubernetes.md).

**Who:** an **Owner** of `ac215-f1whylap` (steps 3 to 5 set permissions). **How long:** about 15
minutes, plus up to an hour of waiting for the first certificate. **Claude has no access to any of
this**; every command below is run by a person.

```bash
bash deploy/k8s_cd_setup.sh preflight        # read only: what exists today
bash deploy/k8s_cd_setup.sh apply            # steps 1 to 6, safe to run again
# then set the two repository variables it prints (step a), merge, watch one deploy, and do step 7
# in the console; this prints the steps and checks the result:
bash deploy/k8s_cd_setup.sh switch-trigger
```

**Done on 2026-12-11** (Yunpeng, project Owner): `apply`, the two repository variables, the first
`make k8s-up` with the certificate, and step 7. First green `deploy` run: #2, commit `f600ab0`,
both platforms.

The steps below are what the script runs, kept as the reference and for the undo commands.

## Before you start

* The race-day setup has been done ([LIVE_AUTOMATION_SETUP.md](LIVE_AUTOMATION_SETUP.md)): it created
  the service account `whylap-k8s-builder` and the trigger `whylap-k8s`, which this setup reuses.
* `gcloud auth login` as an Owner, and `gcloud config set project ac215-f1whylap`.

```bash
PROJECT=ac215-f1whylap
REGION=us-east1
PROJECT_NUMBER=$(gcloud projects describe $PROJECT --format='value(projectNumber)')
HOST=whylap.endpoints.$PROJECT.cloud.goog
BUILD_SA=whylap-k8s-builder@$PROJECT.iam.gserviceaccount.com
PIPELINE_SA=whylap-pipeline@$PROJECT.iam.gserviceaccount.com
DEPLOY_SA=whylap-gh-deployer@$PROJECT.iam.gserviceaccount.com
REPO=yunpeng-cui/ac215_F1WhyLap
```

## The steps

### 1. Turn on the APIs

```bash
gcloud services enable iamcredentials.googleapis.com sts.googleapis.com artifactregistry.googleapis.com \
  servicemanagement.googleapis.com servicecontrol.googleapis.com endpoints.googleapis.com \
  certificatemanager.googleapis.com
```

* **Cost:** $0. Only use is billed, and nothing here is billed at this size.
* **Undo:** `gcloud services disable <name>` for the ones that were new.

### 2. The fixed name and its certificate

```bash
make k8s-init        # or: bash deploy/platforms.sh edge-init
```

It creates four things that live outside the cluster, so `make k8s-down` never removes them:

| Thing | What it is |
|---|---|
| Endpoints service `$HOST` | publishes the DNS record `name -> address`. `.cloud.goog` is a domain Google shares with every project, so no domain has to be bought. Created parked on `192.0.2.1`, an address nobody can own |
| Certificate `whylap-cert` | Google managed: Google issues and renews it. Issued the first time the cluster is up and the name points at it |
| Certificate map `whylap-certmap` and entry `whylap-cert-entry` | what the Gateway refers to (`networking.gke.io/certmap` in `k8s/gateway.yaml`) |

* **Cost:** $0 (Cloud Endpoints DNS is free; Certificate Manager is free for the first 100 certificates).
* **Undo:** `gcloud certificate-manager maps entries delete whylap-cert-entry --map whylap-certmap`,
  `gcloud certificate-manager maps delete whylap-certmap`,
  `gcloud certificate-manager certificates delete whylap-cert`,
  `gcloud endpoints services delete $HOST`. A deleted Endpoints name cannot be created again for
  30 days (it can be undeleted), so park it instead of deleting it.

### 3. What the cluster builder needs in addition

`make k8s-up` now also finds the release image and points the name at the Gateway. When Cloud Build
runs it, it runs as `whylap-k8s-builder`.

```bash
gcloud projects add-iam-policy-binding $PROJECT --member serviceAccount:$BUILD_SA --role roles/artifactregistry.reader --condition=None
gcloud projects add-iam-policy-binding $PROJECT --member serviceAccount:$BUILD_SA --role roles/certificatemanager.viewer --condition=None
gcloud projects add-iam-policy-binding $PROJECT --member serviceAccount:$BUILD_SA --role roles/serviceusage.serviceUsageViewer --condition=None
gcloud endpoints services add-iam-policy-binding $HOST --member serviceAccount:$BUILD_SA --role roles/servicemanagement.admin
```

* **Access created:** read images, read the certificate's state, see which APIs are on (all read
  only), and change the DNS record of this one name.
* **Undo:** the same commands with `remove-iam-policy-binding`.

### 4. The account GitHub Actions signs in as

```bash
gcloud iam service-accounts create whylap-gh-deployer --display-name "WhyLap deploy from GitHub Actions"
for role in roles/cloudbuild.builds.editor roles/logging.viewer roles/run.viewer roles/container.viewer; do
  gcloud projects add-iam-policy-binding $PROJECT --member serviceAccount:$DEPLOY_SA --role $role --condition=None
done
gcloud iam service-accounts add-iam-policy-binding $PIPELINE_SA --member serviceAccount:$DEPLOY_SA --role roles/iam.serviceAccountUser
gcloud iam service-accounts add-iam-policy-binding $BUILD_SA    --member serviceAccount:$DEPLOY_SA --role roles/iam.serviceAccountUser
```

* **Access created, in plain words:** `whylap-gh-deployer` can start Cloud Builds and read their
  result and logs, see whether Cloud Run and GKE are on and what they serve, and read (not change)
  what runs in the cluster. It can have the two existing triggers run as their own accounts. It
  cannot read the data bucket, change Cloud Run or create a cluster by itself.
* **The strongest part:** being allowed to start builds as `whylap-k8s-builder`, which can create
  and delete clusters. That is what the deploy needs, and it is limited by step 5 to workflows of
  this repository running for `main`.
* **Undo:** `remove-iam-policy-binding` for each, then `gcloud iam service-accounts delete $DEPLOY_SA`.

### 5. Sign-in from GitHub without a key (Workload Identity Federation)

No service account key is created or stored anywhere. GitHub gives each workflow run a short-lived
signed token that says which repository and branch it runs for; Google Cloud accepts it only if it
matches the rule below, and hands back a one-hour login as `whylap-gh-deployer`.

```bash
gcloud iam workload-identity-pools create github --location global --display-name "GitHub Actions"
gcloud iam workload-identity-pools providers create-oidc whylap-repo --location global \
  --workload-identity-pool github --display-name "WhyLap repository, main" \
  --issuer-uri "https://token.actions.githubusercontent.com" \
  --attribute-mapping "google.subject=assertion.sub,attribute.repository=assertion.repository,attribute.ref=assertion.ref" \
  --attribute-condition "assertion.repository=='$REPO' && assertion.ref=='refs/heads/main'"
gcloud iam service-accounts add-iam-policy-binding $DEPLOY_SA --role roles/iam.workloadIdentityUser \
  --member "principalSet://iam.googleapis.com/projects/$PROJECT_NUMBER/locations/global/workloadIdentityPools/github/attribute.repository/$REPO"
```

* **Who may sign in:** GitHub Actions of `yunpeng-cui/ac215_F1WhyLap` running for `refs/heads/main`.
  A workflow on another branch, a pull request from a fork, or another repository is refused.
* **Cost:** $0.
* **Undo:** `gcloud iam workload-identity-pools delete github --location global` (a deleted pool
  name is reserved for 30 days).

Then the two repository variables the workflow reads. They are names, not secrets:

```bash
gh variable set GCP_WORKLOAD_IDENTITY_PROVIDER --repo $REPO \
  --body "projects/$PROJECT_NUMBER/locations/global/workloadIdentityPools/github/providers/whylap-repo"
gh variable set GCP_DEPLOY_SERVICE_ACCOUNT --repo $REPO --body "$DEPLOY_SA"
```

(or on github.com: Settings, Secrets and variables, Actions, Variables). Needs **admin** on the
repository. Until both exist, the `deploy` workflow says "not set up" and deploys nothing.

### 6. Race days: the automation no longer creates or deletes the cluster

```bash
gcloud run jobs update whylap-live-planner --region $REGION --remove-env-vars WHYLAP_K8S_TRIGGER,WHYLAP_K8S_TRIGGER_REGION
gcloud run jobs update whylap-live-runner  --region $REGION --remove-env-vars WHYLAP_K8S_TRIGGER,WHYLAP_K8S_TRIGGER_REGION
```

* **What changes:** the Monday planner sets one timer per Grand Prix (the live runner) instead of
  three, and the runner no longer deletes the cluster when it stops. The live run itself is
  untouched and stays automatic.
* **Why:** the cluster is now started and stopped by a person and stays up until `make k8s-down`.
  With the variable set, a cluster started by hand would be deleted after the next race.
* **GKE still shows live races:** its pods read `gs://ac215-f1whylap-data/live/`, the folder the
  runner writes and Cloud Run reads. One run feeds every platform that is on.
* **Undo:** `CLUSTER_TIMERS=1 bash deploy/live_automation_setup.sh apply`.

### 7. Let only the deploy workflow start the main build

Do this after `deploy.yml` is on `main` and one deploy has run green. Until then a push to `main`
still starts `whylap-main-deploy` by itself, as before, and the workflow starts it a second time
(harmless: the same image, deployed twice).

In the console (gcloud could not change this trigger: `gcloud builds triggers update github
--branch-pattern` answered `INVALID_ARGUMENT`):

1. Open [Cloud Build, Triggers](https://console.cloud.google.com/cloud-build/triggers;region=us-east1?project=ac215-f1whylap), region `us-east1`.
2. `whylap-main-deploy`, Edit.
3. Branch: `^only-started-by-github-actions$` (it was `^main$`). Save.

`bash deploy/k8s_cd_setup.sh switch-trigger` prints these steps and then confirms the pattern.

* **What changes:** the build no longer starts on a push. It starts when the `deploy` workflow asks,
  which is after every test job has passed. Before this, a merge was deployed even when a test failed.
* **Undo:** set Branch back to `^main$` the same way (`bash deploy/k8s_cd_setup.sh unswitch-trigger` checks it).

## Test it

```bash
make k8s-up                    # about 12 minutes; ends with the address and the certificate's state
make k8s-cert-status           # first time: PROVISIONING, then ACTIVE (up to an hour)
curl -s -o /dev/null -w '%{http_code}\n' https://whylap.endpoints.ac215-f1whylap.cloud.goog/healthz   # 200
make deploy-status             # both platforms, what each serves
```

Then merge any small change to `main` and open Actions, `deploy`. The run summary shows one row
per platform: deployed, or skipped because it is off. With the cluster up, the step "Check the
rollout on the cluster" prints `kubectl rollout status` and the pods with the new image.

```bash
make cloudrun-off              # GKE only: the next merge reports Cloud Run as skipped
make cloudrun-on               # back, on the newest release
make k8s-down                  # when done: the cluster costs about $2.50 a day while it exists
```

## What it costs

| | Approx. cost |
|---|---|
| Setup (steps 1 to 7), the name, the certificate, the sign-in | $0 |
| A deploy | two Cloud Build runs, about 10 minutes together, inside the free 2,500 build-minutes a month |
| Cloud Run, on and idle | $0 (it scales to zero). Off: $0 as well, and no request can reach it |
| GKE, while a cluster exists | about $2.50 a day ([docs/guides/kubernetes.md](../docs/guides/kubernetes.md), cost) |
| GKE, down | $0 |

## When something goes wrong

| Symptom | Where to look | What to do |
|---|---|---|
| `deploy` says "NOT SET UP" | the run summary | set the two repository variables (step 5) |
| Sign-in step fails with `unauthorized_client` or "attribute condition" | the step's log | the run is not for `main` of this repository, or step 5's rule has a typo: `bash deploy/k8s_cd_setup.sh preflight` prints it |
| A build step fails with `PERMISSION_DENIED ... iam.serviceAccounts.actAs` | the step's log | step 4's two "may act as" bindings |
| The GKE build fails with a Pulumi lock error | Cloud Build history | someone is running `make k8s-up` or `k8s-down` at the same time; run the workflow again (Actions, `deploy`, Run workflow) |
| The GKE build fails with `no matches for kind "Gateway"` | the build log | the cluster is minutes old and GKE has not installed the Gateway types yet; run `make k8s-up` again |
| `https://whylap.endpoints...` does not answer | `make k8s-cert-status` | `PROVISIONING`: wait (up to an hour the first time). Failed or stuck for hours with the cluster up: `make k8s-cert-reset` |
| The site answers 502 | `make k8s-status` | pods not ready, or the load balancer is still checking them (a few minutes after `k8s-up`) |
| Cloud Run reported "skipped" but should be on | `make deploy-status` | `make cloudrun-on` |
