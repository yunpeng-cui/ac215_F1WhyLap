# Cloud live runner

The deployed Live page no longer depends on a laptop directory. Its data plane is:

```
Cloud Run Job whylap-live-runner
  -> gs://ac215-f1whylap-data/live/<session-key>/
  -> GCS volume /live-share on Cloud Run service whylap-demo
  -> /api/live/*
```

The API and runner both set `WHYLAP_LIVE_ROOT=/live-share/live`. Frozen prediction and replay
artifacts remain in the container under `WHYLAP_ARTIFACT_ROOT`; the GCS mount must not cover that
directory. The API mount disables the GCS Fuse metadata, stat, and type caches because live
manifests are replaced every few seconds; the default 60-second metadata TTL makes a healthy
collector appear frozen.

The growing track binary is written under `WHYLAP_TRACK_STAGE_ROOT` in the runner container and
published as a complete object after every batch. Appending directly through GCS Fuse is unsafe:
an API reader can change the file handle generation and stop the writer with `ESTALE`.

## Per-race inputs

Before starting a race, publish its frozen entry list to:

```
gs://ac215-f1whylap-data/config/<session-key>_entry.json
```

Historical centre-line manifests used by the animation live at:

```
gs://ac215-f1whylap-data/replay-tracks/<season>_<round>/manifest.json
```

The runner picks the newest manifest whose `circuit` matches the session, and a circuit with none
there gets no track map on the Live page. Every manifest built so far is published; after building
a track for a new circuit or season, publish its manifest too (only `manifest.json` is read):

```
for d in data/artifacts/replay-tracks/*/; do
  gcloud storage cp -n "$d/manifest.json" "gs://ac215-f1whylap-data/replay-tracks/$(basename "$d")/manifest.json"
done
```

The Job is single-task, has no retries, and runs one execution for the duration of the race. Its
command materialises `data/artifacts/inrace-live.dvc`, then runs `scripts/live_runner.py` with a
container-local SQLite database. OpenF1 credentials are job environment variables; do not put
them in this repository or in command examples.

## Verification

The job is healthy when all four statements hold:

1. the execution has `runningCount: 1`;
2. Cloud Logging contains `live_start` followed by scored `live_tick` events;
3. `snapshot.json`, `history.json`, and `progress.bin` keep receiving newer generations;
4. the `whylap-demo` revision has the `live-store` GCS volume and serves 100% of traffic.

The browser follows 30 seconds behind the newest position batch. This is intentional: the runner
collects every 15 seconds and the page polls every 8 seconds, so the buffer spans a complete
collector-plus-poll cycle and keeps interpolation continuous instead of stopping between batches.

At the flag, allow the runner to record the final classification, then cancel the execution. The
weekly retraining scheduler is separate and remains Monday 09:00 UTC.

## Race day, automated

Since the race-day automation ([docs/guides/LIVE_AUTOMATION.md](../docs/guides/LIVE_AUTOMATION.md)) the job's
command is `scripts/live_job.sh`, which runs `live_runner.py auto` for the session in
`WHYLAP_SESSION_KEY`. A timer set by the Monday planner starts it 45 minutes before a Grand Prix.
It builds `config/<session-key>_entry.json` itself unless one is already there (a hand-built
entry list still wins), takes `locks/live-runner-<session-key>.json`, and stops 10 minutes after
the chequered flag - nobody cancels it. A file `config/<session-key>_grid.txt` (`VER=1,NOR=2,...`)
overrides the qualifying order when there is a grid penalty. Setup and undo:
[LIVE_AUTOMATION_SETUP.md](LIVE_AUTOMATION_SETUP.md).

Start it by hand for a session: `gcloud run jobs execute whylap-live-runner --region us-east1
--update-env-vars WHYLAP_SESSION_KEY=<key>`. The old manual run is still available through
arguments: `--args run,--entry,/live-share/config/<key>_entry.json`.
