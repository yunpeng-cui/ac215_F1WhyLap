# The weekly loop, as deployed

What fires the pipeline used to exist only inside GCP. Nothing in the repository said what the
schedule ran, when, or with which arguments, so the only way to answer "what will happen on
Monday?" was to have console access and know where to look. These two files are that answer.

```
Cloud Scheduler  whylap-retrain-weekly   cron -> POST to the Vertex AI REST API
  body           weekly-retrain.json     the custom job to create
  image          whylap/retrain:<tag>    built by cloudbuild.retrain.yaml
  entry          scripts/weekly_job.py   collect -> retrain, in that order
```

## Why the body overrides `command`

`Dockerfile.retrain` sets `ENTRYPOINT ["python", "scripts/retrain_job.py"]`, which is still the
right default: refitting by hand on a cut somebody chose is a real thing to want, and it is the
smaller, faster half. The schedule wants the whole loop, so the job spec overrides `command` with
`scripts/weekly_job.py`. One image, two entry points, and the image does not have to guess which
one a given run meant.

## Why the schedule names a season and not a round

`--season 2026` and nothing else. `weekly_job` reads the official calendar and takes the newest
round whose date has passed; a round number written here would be wrong by the next race, and
wrong in the quiet way - the job would keep succeeding on a race it had already trained on.

## Applying a change

Both commands are idempotent. The scheduler is *updated*, not recreated, so its history survives.

```bash
# 1. build the image (from the repository root)
gcloud builds submit --config cloudbuild.retrain.yaml \
  --ignore-file .gcloudignore.retrain --substitutions=_TAG=loop

# 2. point the schedule at the body in this directory
gcloud scheduler jobs update http whylap-retrain-weekly \
  --location=us-east1 \
  --schedule="0 9 * * MON" --time-zone=UTC \
  --uri="https://us-east1-aiplatform.googleapis.com/v1/projects/ac215-f1whylap/locations/us-east1/customJobs" \
  --http-method=POST \
  --update-headers=Content-Type=application/json \
  --message-body-from-file=deploy/weekly-retrain.json \
  --oauth-service-account-email=533259670870-compute@developer.gserviceaccount.com
```

To run it once without waiting for Monday:

```bash
gcloud scheduler jobs run whylap-retrain-weekly --location=us-east1
```

## Promoting a candidate, and the one way to break the loop

A candidate is promoted by hand: fetch `gs://ac215-f1whylap-data/candidates/<season>-<round>/`,
read its `gate.json`, copy the three bundle files over `data/artifacts/inrace-live/`, `dvc add`
and `dvc push` them, and commit the pointer. That commit is the review.

The same directory holds the `raw.dvc` and `processed.dvc` the bundle was fitted on, and those
belong in the same commit. They are also live at `gs://ac215-f1whylap-data/pointers/`, which is
where the job reads and writes them between runs - the container cannot reach git, so the bucket
carries the loop's working copy. See `sync_pointers` in `scripts/weekly_job.py` for why that is
load-bearing rather than tidy.

**The one way to break it:** collect a race on a laptop, commit the pointer, and do not publish
it to `gs://ac215-f1whylap-data/pointers/`. The next scheduled run will read the older pointer,
rebuild the merged table from it and push that, and the race collected locally will be gone from
the bucket - reported as a success, because every step did what it was asked. If you collect
outside the job, copy the two pointers up afterwards.

## Timing

Monday 09:00 UTC. A race ends around 22:00 UTC on Sunday at the latest, so the schedule fires at
least 11 hours later, against the 6-hour settle margin `race_ready` enforces. The margin is not
the reason for the gap - `race_ready` would simply refuse an early run and say so - it is there
so that the usual case is a run that works rather than a run that correctly declines.

## What a run costs

One `n1-standard-4` for the length of the job. The fit measured 133 s in the cloud and collection
adds about 30 s, so call it four minutes with container start, which is under a cent. Everything
here - Vertex, the scheduler, Artifact Registry, the bucket - is in `us-east1`, which is worth
keeping true: a job in another region would still work and would quietly pay egress to read the
training table on every run.

## What this replaced

The schedule used to post a body that ran `retrain_job.py` alone, with
`--processed data/processed/v0.4 --auto 2026 --pull`. That job is correct and it is still the
image's default entry point, but on its own it was not a loop: with nothing collecting, `--auto`
would find the same newest race every Monday, correctly decide it had already trained to that
cut, and exit 0 - a schedule that reports success every week for doing nothing. The body in this
directory runs the collection first.

## What it does not do

It does not change what the deployed service serves, and it does not widen what the project
evaluates itself on. The bundle it fits is copied to
`gs://ac215-f1whylap-data/candidates/<season>-<round>/` next to the `gate.json` that let it
through and the two DVC pointers naming the data it was fitted on. The service reads the bundle
named by `data/artifacts/inrace-live.dvc`, whose md5 changes only in a commit - so promoting a
candidate is a person's edit with a diff, which is what section 5 of `docs/AUTO_RETRAIN.md` asks
for and the reason no token for this repository is anywhere in the job.

The number in `gate.json` is scored on a fixed 2024 period that the new bundle was fitted on, so
it is in-sample for both bundles and is **not** a measure of the model. It is there to catch a
broken pipeline - a bad join, a changed column, a feature gone all-null - which craters even an
in-sample score. `scripts/retrain_job.py` says this at length; it is repeated here because this
is the file somebody reads when they want a number to put in a slide.
