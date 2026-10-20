# WhyLap demo deployment

## Recommendation

Deploy one container to **Google Cloud Run**. It serves the React build, the read-only FastAPI service, and the frozen demo artifacts from one HTTPS origin. Configure a shared demo password hash in the Cloud Run environment and allow Cloud Run to scale to zero.

This is simpler and normally cheaper for this small full-stack demo than splitting the frontend onto Vercel and the API elsewhere. Vercel's platform Password Protection is not included on Hobby; its published Pro price and password add-on make native password protection materially more expensive for one class demo. See [Vercel Deployment Protection](https://vercel.com/docs/deployment-protection), [Vercel pricing](https://vercel.com/pricing), and [Cloud Run pricing](https://cloud.google.com/run/pricing).

## What is already prepared

- Root `Dockerfile`: builds the frontend, installs the API, and bundles frozen artifacts.
- FastAPI serves the SPA and API from the same origin.
- `WHYLAP_DEMO_PASSWORD_SHA256` enables HTTP Basic protection without storing the shared password; without it, local development is unchanged.
- `WHYLAP_DEMO_USER` defaults to `whylap`.
- Cloud Run should use request-based billing, minimum instances `0`, and maximum instances `1` for this demo.

The Parquet exports are intentionally not stored in Git. Their DVC pointers are committed, while the content is stored in the team GCS bucket. Run `dvc pull` after authenticating to GCP. Cloud Build runs the same pull before testing and packaging, so the deployed revision uses the exact hashes committed with that Git revision.

## One-time deployment

Run these from the repository root after installing the Google Cloud CLI. Replace `PROJECT_ID` with the team's actual GCP project ID.

```powershell
gcloud auth login
gcloud config set project PROJECT_ID
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com secretmanager.googleapis.com
```

Compute the shared password hash locally without placing the password in Git or shell history:

```powershell
$secret = Read-Host "Demo password" -AsSecureString
$plain = [System.Net.NetworkCredential]::new('', $secret).Password
$bytes = [System.Text.Encoding]::UTF8.GetBytes($plain)
$sha256 = [System.Security.Cryptography.SHA256]::Create()
$hashBytes = $sha256.ComputeHash($bytes)
$hash = ([System.BitConverter]::ToString($hashBytes)).Replace('-', '').ToLower()
$sha256.Dispose()
Remove-Variable secret, plain, bytes, hashBytes -ErrorAction SilentlyContinue
```

Create the `whylap` Artifact Registry Docker repository once, then build and deploy:

```powershell
dvc pull
gcloud artifacts repositories create whylap --repository-format=docker --location=us-east1
gcloud builds submit --tag us-east1-docker.pkg.dev/PROJECT_ID/whylap/demo:latest
gcloud run deploy whylap-demo `
  --image us-east1-docker.pkg.dev/PROJECT_ID/whylap/demo:latest `
  --region us-east1 `
  --allow-unauthenticated `
  --min 0 `
  --max 1 `
  --set-env-vars "WHYLAP_DEMO_USER=whylap,WHYLAP_DEMO_PASSWORD_SHA256=$hash"
```

Cloud Run prints the permanent HTTPS URL after deployment. Visitors enter username `whylap` and the shared password. A new deployment replaces the revision behind the same URL, so ongoing frontend edits remain easy.

## Continuous deployment from GitHub

The repository includes `cloudbuild.yaml`. A Cloud Build GitHub trigger should run it only after changes are merged or pushed to `main`. The build:

1. restores the exact DVC-tracked pre-race and replay exports from GCS;
2. runs the API test suite;
3. builds and pushes an immutable image tagged with the Git short SHA; and
4. deploys that image to the existing `whylap-demo` service.

The deploy step intentionally does not replace the service's authentication environment variables or public Invoker binding. The password hash remains outside Git, and the public URL stays unchanged.

The regional trigger `whylap-main-deploy` is connected through the GitHub App. It watches `yunpeng-cui/ac215_F1WhyLap`, matches `^main$`, and uses `cloudbuild.yaml`. The selected service account is `whylap-pipeline@ac215-f1whylap.iam.gserviceaccount.com`; it needs permission to read the replay object from GCS, push to the `whylap` Artifact Registry repository, and deploy the existing Cloud Run service.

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

If the trigger is unavailable, commit and merge the next version, pull it locally, install the replay artifact, and rerun the build and `gcloud run deploy` commands. The public URL stays the same. Do not upload frontend source code to GCS; GCS remains for versioned data/model artifacts.

## Pre-deployment checklist

- `npm run build` succeeds in `frontend/`.
- API tests pass.
- `data/artifacts/inrace-logreg-v0.2/predictions.parquet` is present.
- No `.env`, service-account key, or password appears in `git status`.
- Confirm the current GCP billing account and remaining credits with the team before the first deployment.
