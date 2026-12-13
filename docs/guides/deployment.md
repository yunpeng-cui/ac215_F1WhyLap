# WhyLap demo deployment

## Recommendation

Deploy one container to **Google Cloud Run**. It serves the React build, the read-only FastAPI service, and the frozen demo artifacts from one HTTPS origin. Configure a shared demo password hash in the Cloud Run environment and allow Cloud Run to scale to zero.

This is simpler and normally cheaper for this small full-stack demo than splitting the frontend onto Vercel and the API elsewhere. Vercel's platform Password Protection is not included on Hobby; its published Pro price and password add-on make native password protection materially more expensive for one class demo. See [Vercel Deployment Protection](https://vercel.com/docs/deployment-protection), [Vercel pricing](https://vercel.com/pricing), and [Cloud Run pricing](https://cloud.google.com/run/pricing).

## What is already prepared

- Root `Dockerfile`: builds the frontend, installs the API, and bundles frozen artifacts.
- FastAPI serves the SPA and API from the same origin.
- `WHYLAP_DEMO_PASSWORD_SHA256` enables HTTP Basic protection without storing the shared password; without it, local development is unchanged.
- `WHYLAP_DEMO_USER` defaults to `whylap`.
- Cloud Run uses request-based billing, minimum instances `0` (scale to zero) and maximum instances `3` (see `cloudbuild.yaml`).

The Parquet exports are not stored in Git. Their DVC pointers are committed, the content is in the team GCS bucket. Run `make data-pull` after authenticating to GCP. Cloud Build runs the same pull before testing and packaging, so the deployed revision serves the exact hashes committed with that Git revision.

## One-time deployment

Run these from the repository root after installing the Google Cloud CLI. Replace `PROJECT_ID` with the team's actual GCP project ID.

```bash
gcloud auth login
gcloud config set project PROJECT_ID
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com secretmanager.googleapis.com
```

Compute the shared password hash locally without putting the password in Git or shell history (`read -s` does not echo it):

```bash
read -s -p "Demo password: " pw; echo
hash=$(printf '%s' "$pw" | shasum -a 256 | cut -d' ' -f1); unset pw
```

Create the `whylap` Artifact Registry Docker repository once, then build and deploy:

```bash
make data-pull
gcloud artifacts repositories create whylap --repository-format=docker --location=us-east1
gcloud builds submit --tag us-east1-docker.pkg.dev/PROJECT_ID/whylap/demo:latest
gcloud run deploy whylap-demo \
  --image us-east1-docker.pkg.dev/PROJECT_ID/whylap/demo:latest \
  --region us-east1 \
  --allow-unauthenticated \
  --min 0 \
  --max 3 \
  --set-env-vars "WHYLAP_DEMO_USER=whylap,WHYLAP_DEMO_PASSWORD_SHA256=$hash"
```

Cloud Run prints the permanent HTTPS URL after deployment. Visitors enter username `whylap` and the shared password. A new deployment replaces the revision behind the same URL, so ongoing frontend edits remain easy.

## Continuous deployment from GitHub

A merge to `main` is deployed by the GitHub Actions workflow [`deploy`](../../.github/workflows/deploy.yml), after the `tests` workflow has passed for that commit, to **every platform that is on**:

```
merge to main -> tests (tests.yml) pass -> deploy (deploy.yml)
  1. image      Cloud Build `whylap-main-deploy` runs cloudbuild.yaml: restore the DVC artifacts, run the API
                suite, build, push demo:<commit> and move the tag demo:release
  2. Cloud Run  last step of the same build: new revision of `whylap-demo`, if the Cloud Run site is on
  3. GKE        Cloud Build `whylap-k8s` runs cloudbuild.k8s.yaml (make k8s-deploy): Pulumi rolls the image out
                pod by pod, if a cluster is running
  4. checks     from the Actions runner: the Cloud Run revision's image; kubectl rollout status and the pods
```

The run page ends with one row per platform: deployed, or skipped because it is off. A skip is not a failure.

| Platform | "On" means | Switch | Address |
|---|---|---|---|
| Cloud Run | the service accepts requests from the internet | `make cloudrun-on` / `make cloudrun-off` | https://whylap-demo-533259670870.us-east1.run.app |
| GKE | a cluster is running | `make k8s-up` / `make k8s-down` | https://whylap.endpoints.ac215-f1whylap.cloud.goog |

`make deploy-status` shows which is on and which image each serves. Any combination works:

* **Both on:** both get every merge and serve the same commit.
* **Cloud Run only** (the usual state, about $0 a month): the cluster is down and costs nothing. `make k8s-up` starts it on the newest release, and from then on it gets every merge.
* **GKE only:** `make cloudrun-off`. The Cloud Run address answers 404, no instance starts, nothing is billed, and merges skip it. `make cloudrun-on` opens it again on the newest release.
* **Both off:** a merge still builds and tags the release, so whichever is switched on next starts from it.

Three things to know about "off" for Cloud Run:

* It closes the door (ingress `internal`); it does not delete the service. The service definition is where the demo password and the API keys are kept, and `make k8s-up` copies them from there. Deleting the service would break the GKE deployment.
* An idle Cloud Run service already costs nothing, because it scales to zero. Switching it off takes away the public address and any cost from visitors; it does not make an idle service cheaper. GKE only is therefore the more expensive way to run: about $2.50 a day while the site is reachable ([kubernetes.md](kubernetes.md), cost).
* The live runner and the weekly planner are Cloud Run *jobs*, not this service. They keep running and keep feeding the bucket that both platforms read.

**Who does what.** The workflow holds no key. It signs in with Workload Identity Federation as `whylap-gh-deployer`, which may start the two builds and read (not change) Cloud Run and GKE. The builds run as the accounts they always had: `whylap-pipeline` for the image and Cloud Run (it reads the data bucket, pushes to the `whylap` Artifact Registry repository and deploys the existing service), `whylap-k8s-builder` for the cluster. One-time setup, with every permission and its undo: [deploy/K8S_CD_SETUP.md](../../deploy/K8S_CD_SETUP.md).

The Cloud Run deploy step intentionally does not replace the service's authentication environment variables or public Invoker binding. The password hash remains outside Git, and the public URL stays unchanged.

The trigger `whylap-main-deploy` is connected through the GitHub App to `yunpeng-cui/ac215_F1WhyLap` and uses `cloudbuild.yaml`. Until MS5 it started on every push to `main`, at the same time as the tests and without waiting for them, and deployed Cloud Run only. It now has a branch pattern no branch matches and is started by the `deploy` workflow (setup guide, step 7).

## Race Agent API key

The Race Agent needs `DEEPSEEK_API_KEY` at runtime. Without it the app still works and the Agent page says it is not configured. The demo currently sets it as a plain Cloud Run environment variable on `whylap-demo` (`gcloud run services update whylap-demo --region us-east1 --update-env-vars DEEPSEEK_API_KEY=...`); later deployments from `cloudbuild.yaml` keep it, like the password hash. Secret Manager is the stricter option and needs a project Owner to grant access:

```bash
printf '%s' "$DEEPSEEK_API_KEY" | gcloud secrets create deepseek-api-key --data-file=-
gcloud secrets add-iam-policy-binding deepseek-api-key \
  --member="serviceAccount:$(gcloud run services describe whylap-demo --region us-east1 --format='value(spec.template.spec.serviceAccountName)')" \
  --role=roles/secretmanager.secretAccessor
gcloud run services update whylap-demo --region us-east1 --update-secrets=DEEPSEEK_API_KEY=deepseek-api-key:latest
```

If the service runs as the default compute service account, the `describe` command prints nothing; use `PROJECT_NUMBER-compute@developer.gserviceaccount.com` as the member. Locally, put `DEEPSEEK_API_KEY=...` in `.env` for Docker Compose (never committed), or export it in the shell before `uv run uvicorn main:app`. `DEEPSEEK_MODEL` (default `deepseek-flash`) selects the model.

## Race Agent logs

All other API and pipeline logs (requests, errors, predictions, step summaries) are described in [monitoring.md](monitoring.md).

Every agent question writes one JSON line to stdout (`agent.py`, `log_question`): outcome (`ok`, `error`, `not_configured`, `rate_limited`), duration, race/lap context, each tool call with its endpoint, status and time, token usage, and the first 300 characters of the question and the answer. The API key and the full tool data are never logged. `message` holds a one-line summary such as `[agent] ok 2266ms 1 tool(s) 5027 tok 2025_24 lap 12 | Q: ...`.

- Local `uv run uvicorn ...`: the lines appear in that terminal.
- Docker Compose: `docker compose logs -f api | grep '\[agent\]'`.
- Cloud Run: Console → Cloud Run → `whylap-demo` → Logs, filter `jsonPayload.event="agent_query"`; or from a shell:

```bash
gcloud logging read 'resource.labels.service_name="whylap-demo" AND jsonPayload.event="agent_query"' \
  --project ac215-f1whylap --limit 20 --format='value(timestamp, jsonPayload.message)'
```

Questions typed into the demo are therefore stored in the project's Cloud Logging (default retention 30 days). Set `WHYLAP_AGENT_LOG=0` to turn this off.

## Manual update fallback

To deploy `main` again without a new merge: Actions, `deploy`, Run workflow. From a laptop, the same two builds: `bash deploy/run_build.sh whylap-main-deploy $(git rev-parse origin/main)` and, with a cluster up, `make k8s-up`.

If Cloud Build is unavailable, commit and merge the next version, pull it locally, run `make data-pull`, and rerun the build and `gcloud run deploy` commands. The public URL stays the same. Do not upload frontend source code to GCS; GCS remains for versioned data/model artifacts.

## Pre-deployment checklist

- `npm run build` succeeds in `frontend/`.
- `make test` passes.
- `make data-pull` restored `data/artifacts/prerace-v0.2/features_and_predictions.parquet` and `data/artifacts/inrace-logreg-v0.2/predictions.parquet`.
- No `.env`, service-account key, or password appears in `git status`.
- Confirm the current GCP billing account and remaining credits with the team before the first deployment.
