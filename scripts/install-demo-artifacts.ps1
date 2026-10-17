param(
  [string]$Bucket = "gs://ac215-f1whylap-data",
  [string]$Version = "inrace-logreg-v0.2"
)

$ErrorActionPreference = "Stop"
$repoRoot = Split-Path -Parent $PSScriptRoot
$destination = Join-Path $repoRoot "data\artifacts\$Version"
New-Item -ItemType Directory -Force -Path $destination | Out-Null

if (-not (Get-Command gcloud -ErrorAction SilentlyContinue)) {
  throw "Google Cloud CLI is required. Install it, run 'gcloud auth login', and retry."
}

$source = "$Bucket/models/$Version/predictions.parquet"
Write-Host "Downloading $source"
gcloud storage cp $source (Join-Path $destination "predictions.parquet")

Write-Host "Replay artifact installed at $destination"
