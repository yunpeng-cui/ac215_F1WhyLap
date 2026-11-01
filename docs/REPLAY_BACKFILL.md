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

## 2024 coverage as published on 2026-11-01

Produced by Vertex job `6968030902374891520` and versioned from the staging prefix. The job
exits non-zero when any race fails, so a clean exit is not the acceptance criterion; the
inventory below is.

| | races |
|---|---|
| tracks | 23 of 24 |
| full three-model explanation packs | 18 of 24 |

Two distinct gaps, neither of them "the job failed":

* **Round 22 has no track.** It was never selected. Las Vegas starts at 22:00 local in UTC-8, so
  OpenF1 dates the session 2024-11-24 and Ergast dates the race 2024-11-23, and the exact-date
  join silently returned 23 races. `round_for_start` now tolerates the midnight roll; rerunning
  `--rounds 22` fills this in.
* **Rounds 8, 15, 18, 21 and 23 have no packs.** `explain_race.py --verify-against` refuses them:
  between 219 and 571 of roughly a thousand probabilities per race differ from the published
  artifact against a 1e-6 tolerance. That is three orders of magnitude above float noise, so the
  refusal is believed and nothing is published for those races - Replay shows the track with no
  `Why` panel, which is the intended degradation.

  Not yet known: whether LightGBM and the EBM also disagree on those five. Conditional Logit is
  scored first and the per-race handler abandons the race on the first failure, so the other two
  models were never run there. Diagnosing this should start by running one of the five with
  `--model lightgbm` directly.

Round 20 is the control for the whole set. It was already published, and refitting it now yields
a different file - the `as_of` stamp moves and float reprs shift - while the probabilities agree
to 1e-12 and the pack verifies 1213/1213. Regeneration is therefore faithful, and the five
failures are a property of those races rather than of rerunning the job.

### Cost of carrying this in the image

`Dockerfile` copies `data/artifacts/` whole, and the packs are roughly 8.5 MB each. Publishing
these took that tree from 48 MB to 493 MB, which lands in the demo image and so in build time and
cold start. If that becomes a problem, the packs are tracked one file per pack precisely so a
build can restore a subset; the tracks are only 21 MB and are not the issue.
