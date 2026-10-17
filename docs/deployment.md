# WhyLap demo deployment

## Recommendation

Deploy one container to **Google Cloud Run**. It serves the React build, the read-only FastAPI service, and the frozen demo artifacts from one HTTPS origin. Configure a shared demo password through Secret Manager and allow Cloud Run to scale to zero.

This is simpler and normally cheaper for this small full-stack demo than splitting the frontend onto Vercel and the API elsewhere. Vercel's platform Password Protection is not included on Hobby; its published Pro price and password add-on make native password protection materially more expensive for one class demo. See [Vercel Deployment Protection](https://vercel.com/docs/deployment-protection), [Vercel pricing](https://vercel.com/pricing), and [Cloud Run pricing](https://cloud.google.com/run/pricing).

## What is already prepared

- Root `Dockerfile`: builds the frontend, installs the API, and bundles frozen artifacts.
- FastAPI serves the SPA and API from the same origin.
- `WHYLAP_DEMO_PASSWORD` enables HTTP Basic protection; without it, local development is unchanged.
- `WHYLAP_DEMO_USER` defaults to `whylap`.
- Cloud Run should use request-based billing, minimum instances `0`, and maximum instances `1` for this demo.

The in-race `predictions.parquet` is intentionally not stored in Git. It must exist locally before the cloud build; run `scripts/install-demo-artifacts.ps1` after authenticating to GCP.

## One-time deployment

Run these from the repository root after installing the Google Cloud CLI. Replace `PROJECT_ID` with the team's actual GCP project ID.

```powershell
gcloud auth login
gcloud config set project PROJECT_ID
gcloud services enable run.googleapis.com cloudbuild.googleapis.com artifactregistry.googleapis.com secretmanager.googleapis.com
```

Create the shared password without placing it in Git or shell history:

```powershell
$secret = Read-Host "Demo password" -AsSecureString
$plain = [System.Net.NetworkCredential]::new('', $secret).Password
$plain | gcloud secrets create whylap-demo-password --data-file=-
Remove-Variable plain
```

Create the `whylap` Artifact Registry Docker repository once, then build and deploy:

```powershell
.\scripts\install-demo-artifacts.ps1
gcloud artifacts repositories create whylap --repository-format=docker --location=us-east1
gcloud builds submit --tag us-east1-docker.pkg.dev/PROJECT_ID/whylap/demo:latest
gcloud run deploy whylap-demo `
  --image us-east1-docker.pkg.dev/PROJECT_ID/whylap/demo:latest `
  --region us-east1 `
  --allow-unauthenticated `
  --min 0 `
  --max 1 `
  --set-env-vars WHYLAP_DEMO_USER=whylap `
  --set-secrets WHYLAP_DEMO_PASSWORD=whylap-demo-password:latest
```

Cloud Run prints the permanent HTTPS URL after deployment. Visitors enter username `whylap` and the shared password. A new deployment replaces the revision behind the same URL, so ongoing frontend edits remain easy.

## Updating the demo

Commit and merge the next version, pull it locally, then rerun the build and `gcloud run deploy` commands. The public URL stays the same. Do not upload frontend source code to GCS; GCS remains for versioned data/model artifacts.

## Pre-deployment checklist

- `npm run build` succeeds in `frontend/`.
- API tests pass.
- `data/artifacts/inrace-logreg-v0.2/predictions.parquet` is present.
- No `.env`, service-account key, or password appears in `git status`.
- Confirm the current GCP billing account and remaining credits with the team before the first deployment.
