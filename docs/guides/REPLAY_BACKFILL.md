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

## 2024 coverage, as first published on 2026-11-01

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
  `--rounds 22` filled this in on 2026-11-12.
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


## 2024-2026 coverage, as published on 2026-11-12

| | 2024 | 2025 | 2026 |
|---|---|---|---|
| races the release models score | 24 of 24 | 23 of 24 | 20 of 20 |
| replay tracks | 24 | 23 | 19 |

2025 and 2026 are the held-out test period; `docs/modeling/EXPERIMENTS.md` section nine is the record of
evaluating on it, and `backtest_job.py` is what produced the predictions.

Three absences, each with a cause recorded somewhere other than this file:

* **2025 round 6 (Miami) has nothing at all.** The processor excludes it from the training table
  with `35% of lap rows have no tyre data` in `race_quality.parquet`, so no model scores it, and
  the track build refuses it separately with `no lap 1 in this session; cannot anchor the replay
  clock`. One broken OpenF1 session, found independently by two parts of the pipeline.
* **2026 round 6 (Monaco) has predictions but no track**: `only 0 position samples on the fastest
  lap; cannot fit a centre line`.
* **2026 rounds 21-23 have not been raced yet.**

The 2024 races that had no packs were filled in afterwards by hand, model by model, because the
backfill abandoned a race on its first failing model. It no longer does - each model gets its own
handler - so a race keeps whatever reproduces.

That partly answers the question left open above. What is published for the six is:

    R08 lightgbm        R18 condlogit lightgbm        R22 ebm lightgbm
    R15 lightgbm        R21 lightgbm                  R23 lightgbm

So **LightGBM reproduces on all six**, and condlogit reproduces on R18 after all. The EBM is
confirmed only on R22; on the other five it has still never been run, because the per-race
handler skipped it. Those five would now be attempted, and are the cheapest remaining way to
finish answering this.
### Cost of carrying this in the image

`Dockerfile` copies `data/artifacts/` whole, so whatever is published here lands in the demo
image and therefore in build time and cold start. A pack is about 9.8 MB of JSON, and covering
2024-2026 means roughly 180 of them - 1.8 GB in the image.

They are stored gzipped for that reason: 1.5 MB each, about 270 MB for the full set. The API
reads either spelling (`EXPLANATION_SUFFIXES` in `main.py`), so packs published before this are
still served and a half-converted directory does not look like a half-empty one.

This also replaced one `.dvc` pointer per pack with one for the directory. The per-pack pointers
existed so a build could restore a subset, which was worth something when the set was 457 MB and
is not worth 190 files in git now that it is 94 MB - removing the 62 that already existed took
ten minutes of process startup on its own. The tracks have always been a single directory output
and are 62 MB for 66 races.
