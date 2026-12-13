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
#    _COMMIT is what a run manifest reports as the code that produced it:
#    `builds submit` uploads a tarball rather than a checkout, so nothing fills
#    it in by itself, and the image carries no .git for git_commit() to ask.
gcloud builds submit --config cloudbuild.retrain.yaml \
  --ignore-file .gcloudignore.retrain \
  --substitutions=_TAG=loop,_COMMIT=$(git rev-parse HEAD)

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

Since MS5 step 1 also happens on its own: a push to `main` that changes the training code starts
`.github/workflows/retrain.yml`, which builds `retrain:<commit>`, runs the job once with `--refit`,
and moves the `loop` tag to the new image only if the gate passed
([docs/guides/ml-workflow.md](../docs/guides/ml-workflow.md)).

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
candidate is a person's edit with a diff, which is what section 5 of `docs/design/AUTO_RETRAIN.md` asks
for and the reason no token for this repository is anywhere in the job.

The number in `gate.json` is scored on a fixed 2024 period that the new bundle was fitted on, so
it is in-sample for both bundles and is **not** a measure of the model. It is there to catch a
broken pipeline - a bad join, a changed column, a feature gone all-null - which craters even an
in-sample score. `scripts/retrain_job.py` says this at length; it is repeated here because this
is the file somebody reads when they want a number to put in a slide.

## Catching up a race the loop declined

`deploy/catch-up-collect.json` runs the same loop with `--catch-up 0`, which offers every
finished round of the season instead of only the newest. `collect_job` reports and skips the ones
already in the table, so this is safe to run at any time and costs a check per race.

It exists because the loop used to lose a race permanently. 2026 round 19 was offered twice on
the Monday after it and refused both times - once inside the six-hour settling window, once while
OpenF1 and the official classification disagreed about P7 to P9 - and the next run a week later
asked only for the newest race, got round 20, and never looked back. Both runs ended `step_done`.
The default is now four, which covers a stewards' decision that takes a fortnight to settle; zero
is for a gap further back than that.

```bash
gcloud ai custom-jobs create --region=us-east1 --project=ac215-f1whylap \
  --display-name=whylap-catch-up-collect --config=deploy/catch-up-collect.json
```

Not every absent race is a gap to close. 2025 round 6 is excluded by the processor's own quality
gate, with the reason recorded in `race_quality.parquet`: `35% of lap rows have no tyre data`.
Re-collecting is worth one attempt in case OpenF1 has since filled the stints in, but if it has
not, the race stays out and that is the gate working.

## Evaluating on the held-out period

`backtest_job.py` runs one expanding-window backtest and publishes the result. It is the only way
2025 and 2026 get per-race predictions, and therefore the only way Replay can offer those
seasons at all - `retrain_job` refuses to widen the evaluation on purpose, because doing so
decides what the project may claim.

**Run this once per model, read the numbers, and write them into the experiment record before
anything is served from them.** The point of the held-out period is that its number was produced
before anyone tuned against it; the record is what makes that checkable afterwards, and the job
logs a timestamped `backtest_done` line with the metrics for the same reason.

```bash
# edit --model in the body, or override it per run
gcloud ai custom-jobs create --region=us-east1 --project=ac215-f1whylap \
  --display-name=whylap-backtest-test-condlogit --config=deploy/backtest-test.json
```

The configuration is not in the request body: the job reads it from the released bundle's
`manifest.json`, so the test-period run is provably the configuration that was released rather
than one retyped into a JSON file.

Output lands at `gs://ac215-f1whylap-data/backtests/test/<model>/` as `predictions.parquet` and
`run.json`. Publishing it means concatenating those rows onto the bundle's existing
`predictions.parquet` - the file already carries a `split` column, currently `validation`
throughout, which is where `test` belongs - then `dvc add`, `dvc push`, and committing the
pointer. The existing `metrics.json` stays as it is: it reports validation, and the test numbers
are a separate record, not a replacement.

To stop any of these:

```bash
gcloud ai custom-jobs cancel JOB_ID --region=us-east1 --project=ac215-f1whylap
```
