# Windows helper: download the in-race predictions from GCS into data/artifacts/<Version>,
# so the local API can serve Race Replay. Run: .\scripts\install-demo-artifacts.ps1
# Parameters: source bucket and model version (defaults match the team setup)
param(
  [string]$Bucket = "gs://ac215-f1whylap-data",
  [string]$Version = "inrace-logreg-v0.2"
)

# Stop on the first error; create the destination folder next to the other artifacts
$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
$destination = Join-Path $repoRoot "data\artifacts\$Version"
New-Item -ItemType Directory -Force -Path $destination | Out-Null

# Needs the gcloud CLI, logged in with access to the bucket
if (-not (Get-Command gcloud -ErrorAction SilentlyContinue)) {
  throw "Google Cloud CLI is required. Install it, run 'gcloud auth login', and retry."
}

# Copy models/<Version>/predictions.parquet from the bucket
$source = "$Bucket/models/$Version/predictions.parquet"
Write-Host "Downloading $source"
gcloud storage cp $source (Join-Path $destination "predictions.parquet")

Write-Host "Replay artifact installed at $destination"
