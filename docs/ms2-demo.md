# MS2 local demo

## One-time setup

From the repository root in PowerShell:

    $env:UV_CACHE_DIR = '..\work\uv-cache'
    $env:UV_PYTHON_INSTALL_DIR = '..\work\uv-python'
    uv sync --project src/api-service --python 3.12
    cd frontend
    npm ci
    cd ..

## Start

Terminal 1:

    cd src/api-service
    uv run uvicorn main:app --reload --host 127.0.0.1 --port 8000

Terminal 2:

    cd frontend
    npm run dev

Open http://127.0.0.1:5173.

## Demo flow

1. Race Center: show 172 historical races and the independent Pre-Race/Replay capability badges.
2. Pre-Race: choose 2025 R1, keep Original as default, enable model comparison, then enable actual results. Explain continuous position scores and this-race error.
3. Evaluation: show Original test split (958 rows / 48 races), baseline comparison, and calibration. Switch to Expanded to show that extra features did not automatically improve every held-out metric.
4. Replay: choose 2025 R24, step through laps, select a driver, and use Play/speed controls. Show that the probability history stops at the displayed lap.
5. Evaluation: switch to In-Race to show overall and race-stage test metrics against leader/top-three baselines.
6. About: show the pipeline, interpretation limits, and roadmap.

## Verification

    cd frontend
    npm run build

    cd ..\src\api-service
    uv run pytest tests -q -p no:cacheprovider

    cd ..\data-processor
    uv run pytest tests/test_process_inrace.py -q -p no:cacheprovider

## Installed in-race export

The following GCS exports are installed under data/artifacts/inrace-logreg-v0.2/:

- predictions.parquet
- metrics.json
- _meta_inrace.json
- race_quality.parquet
- manifest.json

The full processed feature table is not required by the read-only API or frontend.
