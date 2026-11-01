# Replay asset backfill

Race Replay exposes only races from 2024 onward that all three release candidates scored. The
model predictions already cover all 24 races in the 2024 expanding-window validation. Track
animation and explanations are separate artifacts and must not be inferred from that coverage.

Run the idempotent batch job:

```powershell
uv run --project src/model-trainer python scripts/backfill_replay_assets.py --season 2024 --rounds 1-24
```

It performs two independent operations for each official championship race:

1. Match the OpenF1 race session to the official round by date and build the compressed 4 Hz
   replay track under `data/artifacts/replay-tracks/<race_id>`.
2. Refit Conditional Logit, LightGBM and EBM on strictly earlier races, reproduce the published
   expanding-window probabilities, and write English explanation packs.

Do not put this work in `cloudbuild.yaml`. CI/CD should restore a frozen release, test it and
deploy it; it should not spend hours retraining historical races on every UI merge. For GCP, use
the retraining image as a Vertex AI custom job and override its command with
`python scripts/backfill_replay_assets.py ... --publish-uri
gs://ac215-f1whylap-data/replay-backfill/2024`. The job stages its output in GCS because a Vertex
worker's disk disappears when it exits. Restore that staging prefix locally, then version and
publish the result:

The checked-in request template is `deploy/replay-backfill.json`. Submit it only after rebuilding
the `retrain:loop` image from the current commit; older images do not contain this command.

```powershell
uvx --python 3.12 --from dvc-gs dvc add data/artifacts/replay-tracks
uvx --python 3.12 --from dvc-gs dvc add data/artifacts/explanations/*.json
uvx --python 3.12 --from dvc-gs dvc push
```

Commit the changed `.dvc` pointers. The existing main-branch Cloud Build then restores the exact
version, builds the demo image and redeploys the unchanged Cloud Run URL.

For every newly completed race, the weekly pipeline should run this script for that round after
the release predictions have been produced. A race becomes Simulated Live-ready only when it has
all three prediction sets and a track artifact; explanations add the full `Why` panel but are not
allowed to invent a reason when absent.
