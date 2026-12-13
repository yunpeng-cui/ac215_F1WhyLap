# Race-day automation

Until now a race weekend needed a person four times: build the entry list after qualifying, start
the Cloud Run Job `whylap-live-runner`, bring the Kubernetes cluster up with `make k8s-up`, and,
after the flag, cancel the job and run `make k8s-down`. A forgotten stop kept costing money and
kept using the shared OpenF1 rate limit (docs/guides/LIVE_RUNBOOK.md, FP1 2026-10-30).

Now a weekly planner sets timers, the timers start the cluster and the runner, and the runner
builds its own entry list, stops itself after the chequered flag and takes the cluster down.
One-time setup: [deploy/LIVE_AUTOMATION_SETUP.md](../../deploy/LIVE_AUTOMATION_SETUP.md).

> **Since MS5 (2026-12-11) the automation starts the live run only; it no longer creates or deletes
> the Kubernetes cluster.** The cluster is started by a person (`make k8s-up`) and stays up until a
> person deletes it. With the cluster timers on, a cluster started by hand was deleted after the
> next race. Nothing was lost for the Live page: the runner writes one set of files to the bucket,
> and every platform that is on reads them (Cloud Run always, GKE whenever a cluster is up).
>
> What that changes below: the `k8s-up` and `k8s-down` timers are not set, and step 5 of the runner
> ("trigger make k8s-down") does nothing. The switch is one variable, `WHYLAP_K8S_TRIGGER`, now
> absent from the two jobs; the code and its tests are unchanged, and
> `CLUSTER_TIMERS=1 bash deploy/live_automation_setup.sh apply` turns the old behaviour back on.
> The rest of this page describes the automation as built, including the cluster part.

```
Mon 10:00 UTC   Cloud Scheduler -> whylap-live-planner (scripts/live_planner.py)
                  reads OpenF1 sessions, keeps Grands Prix in the next 8 days,
                  creates three Cloud Tasks per race, named <kind>-<session key>-<scheduled start>

start - 45 min  race timer      -> Cloud Run Job whylap-live-runner, WHYLAP_SESSION_KEY=<key>
                                   scripts/live_job.sh -> live_runner.py auto:
                                     1. re-read the session; moved later?  cancel the old cluster timers,
                                        re-arm for the new start, cluster down, exit
                                     2. take the lock gs://ac215-f1whylap-data/locks/live-runner-<key>.json
                                     3. entry list: config/<key>_entry.json if present, else build it
                                     4. run the usual loop, stop at chequered flag + 10 min (cap: start + 4 h)
                                     5. release the lock, trigger make k8s-down
start - 40 min  k8s-up timer    -> Cloud Build trigger whylap-k8s (cloudbuild.k8s.yaml) -> make k8s-up
                                   (about 10 min, so the GKE site is up ~30 min before lights out)
start + 5 h     k8s-down timer  -> make k8s-down again (backstop; nothing happens if already down)
```

GKE now serves the Live page too: the app's pods mount the bucket's `live/` folder read-only, the
same files the Cloud Run site reads, so both show the same race.

## Decisions

| Decision | Why |
|---|---|
| A weekly planner with exact timers, not a checker every few minutes | 4 runs a month instead of ~8,600. Duplicate protection is free: Cloud Tasks refuses a task name it has seen, and the name holds the session key and the scheduled start |
| The runner decides when it is over | It already downloads race control every 15 s. The chequered flag is in its own database, so stopping costs no extra request. Grace of 10 min so the final laps and classification are recorded |
| Three safety nets for stopping | Flag + 10 min; 4 h after the scheduled start (a GP is capped at 3 h including red flags); Cloud Run task timeout 5 h. Plus the k8s-down timer at start + 5 h for the cluster |
| A moved race is handled by the runner, not the planner | A weekly planner cannot see a mid-week change. The runner re-reads the start time when it wakes; if the race is now more than an hour away it cancels the old start's cluster timers (otherwise the old backstop could take the cluster down mid-race), sets new timers and exits within a minute. The race timer passes the start it was set for in `WHYLAP_SCHEDULED_START` |
| Cluster up 40 min before, after the runner | Leo's choice (2026-11-29). Nothing depends on the order: the runner writes to the bucket, not the cluster, and the pods read whatever is there when they start. `make k8s-up` takes about 10 min, so the GKE site is up about 30 min before lights out |
| Lock in Cloud Storage with `ifGenerationMatch` | Two runners publishing one session interleave their writes. A conditional create means only one can win, even if two start in the same second. A heartbeat every tick lets a crashed runner's lock be taken over after 5 min |
| Grid = qualifying order, overridable by a file | OpenF1 has no starting grid before the race (`starting_grid` 404s). Penalties are not in the qualifying feed, so `config/<key>_grid.txt` (`VER=1,NOR=2,...`) wins when a person writes one |
| Lap count from `deploy/race_laps.json`, never guessed | OpenF1 does not publish it, and without it `RaceProgress` sits at 1.0 for the whole race (entry_list.py). A missing circuit makes the runner refuse to start; the planner warns on Monday |
| Grands Prix only | The in-race model is trained on Grands Prix (project scope). Practice carries reserve drivers the model cannot identify |
| Cluster up 40 min before, only around races | ~$0.45 a race against $3-5 a day left on. No fixed IP: the GKE address changes each race and is printed in the build log; the Cloud Run site keeps its permanent HTTPS address |
| `make k8s-up/down` run by Cloud Build | One way to deploy, the same Makefile targets people run by hand. Cloud Build only supplies the tools a laptop has |
| Plain HTTPS calls (`scripts/gcp_rest.py`), not Google client libraries | Six REST calls; `httpx` is already in every image. No new Python dependency |
| `run` is unchanged | `live_runner.py run` on a laptop or in a rehearsal still loops until stopped. Only `auto` stops by itself |

## Changelog

**Nothing existing is deleted.** Every change adds a file or adds an option; the manual race day in
docs/guides/LIVE_RUNBOOK.md still works as written.

### New files

| File | What it is |
|---|---|
| `scripts/live_planner.py` | The Monday job. `upcoming_races` (Grands Prix in the next 8 days), `timers_for` (the three timers), `schedule_race` (creates them; "exists" when already there), `cancel_cluster_timers` (for a moved race), `input_warnings` (missing lap count). `--dry-run` prints without creating |
| `scripts/live_auto.py` | The runner's unattended decisions, kept network-free so they can be tested: `start_check`, `chequered_at` + `StopRule`, `grid_from_classification`, `total_laps`, `RunnerLock` (bucket object or local file) |
| `scripts/gcp_rest.py` | `Settings` (from `WHYLAP_*` environment variables; off unless `WHYLAP_GCP_PROJECT` is set) and `Gcp`: create or delete a Cloud Task, run the k8s trigger, conditional read/write/delete of the lock object. Token from the Cloud Run metadata server |
| `scripts/live_job.sh` | The runner job's command: `dvc pull` the model bundle, then `live_runner.py auto` (or the arguments given, for a hand-run rehearsal) |
| `deploy/race_laps.json` | Scheduled Grand Prix laps for 24 circuits, keyed by OpenF1 `circuit_short_name`. **Check a new circuit (2026 Madrid, "Madring") before its first race** |
| `cloudbuild.k8s.yaml` | Cloud Build config: installs make, the GKE login plugin, uv and pulumi, then `make k8s-${_ACTION}` |
| `deploy/live_automation_setup.sh` | The one-time setup as a script: `preflight` (read only), `apply` (steps 1 to 9, safe to run again), `test`, `logs` |
| `k8s/serviceaccount.yaml` | Kubernetes service account `whylap-app`, the pods' identity for reading the bucket |
| `deploy/LIVE_AUTOMATION_SETUP.md` | One-time GCP setup: ten steps, each with its cost, the access it creates and its undo command |
| `docs/guides/LIVE_AUTOMATION.md` | This file |
| `src/data-collector/tests/test_live_automation.py` | 21 tests: planner, timers, task names and bodies, duplicate planning, cancelling a moved race's timers, lap table, stop rule, lock races and takeover, file lock |
| `src/model-trainer/tests/test_live_runner_auto.py` | 15 tests: `auto` on every way out (on time, moved, moved with old timers to cancel, second runner, crash, no entry list, laptop), entry list building/override/retry/give-up, and the run loop with and without a stop rule |

### Changed files

| File | Change | Behaviour change |
|---|---|---|
| `scripts/live_runner.py` | New `auto` subcommand and functions `auto`, `ensure_entry`, `race_session`, `event_name`, `official_round`; `run()` gains optional `stop_rule` and `on_tick`; the qualifying-session lookup moved into `qualifying_session()` (used by `publish_qualifying` as before); new `CONFIG_ROOT` | None for `run`, `fit`, `qualifying`. `auto` is new |
| `deploy/pulumi/__main__.py` | Cluster: Workload Identity and the Cloud Storage FUSE add-on. Node pool: `GKE_METADATA`. App: adds `k8s/serviceaccount.yaml` | `make k8s-up` creates a cluster with those two features. If a cluster is up when this is first applied, its nodes are replaced once (a few minutes). Needs setup step 7, or the app's pods wait for their volume |
| `k8s/deployment.yaml` | `serviceAccountName: whylap-app`; FUSE annotations with small sidecar requests (50m CPU, 64Mi); `WHYLAP_LIVE_ROOT=/live-share/live`; read-only `live-share` volume of `gs://ac215-f1whylap-data/live/` with caches off | The Live page on GKE shows live races. Each pod gets a small helper container |
| `Dockerfile.retrain` | Copies `deploy/race_laps.json` into the image | The runner image can read the lap table |
| `Makefile` | `live-plan-now`, `live-plan-dry`, `live-auto-off`, `live-auto-on` | None for existing targets |
| `deploy/LIVE_CLOUD.md`, `docs/guides/kubernetes.md`, `docs/guides/LIVE_RUNBOOK.md` | Sections pointing here | Docs only |

### Differences from the plan

- The plan proposed two job YAML files (`deploy/live-runner-job.yaml`, `deploy/live-planner-job.yaml`).
  They are `gcloud run jobs update/create` commands in the setup guide instead: replacing the runner
  job from a file would have to carry the OpenF1 password, which must not be in the repository.
  `--update-env-vars` changes the job and leaves those variables alone.
- The runner keeps its current identity rather than moving to the new robot account, so its existing
  access to the bucket and the DVC remote cannot break. It gets the timer and build rights it needs.
- The bucket read permission for the GKE pods is granted once by hand (setup step 7) rather than by
  Pulumi, so `make k8s-down` never removes it and the builder account needs no IAM-admin rights.
- The planner needs no OpenF1 login: it runs on Mondays, outside every live window.
- The track-map check in the plan is not included: the runner already says on the page when a
  circuit has no map, and reading every published manifest weekly added code for a warning.

## Tests

```bash
cd src/data-collector && uv run pytest -q tests/test_live_automation.py
cd src/model-trainer  && uv run pytest -q tests/test_live_runner_auto.py
```

No network: Google Cloud is an `httpx.MockTransport` that keeps object generations the way Cloud
Storage does, and OpenF1 is a fake client. The race used in the loop test is synthetic (a flag at
14:30, data to 16:00), which is enough to show the loop ends on the flag rather than on the data.
**Not tested here, because it needs Google Cloud:** the real API calls, the Cloud Build image's
tools, the GKE volume. Setup step 10 tests those, for about $0.50, without waiting for a race.

## Known limits

- **Grid penalties** are not in OpenF1's qualifying feed. Without a `<key>_grid.txt`, a car with
  a grid penalty starts from its qualifying position in the model's eyes.
- **A race moved earlier** is not caught before its old timer: the runner then starts late. F1
  moves races in their final week almost never; the runner logs the start it found.
- **Ergast/Jolpica down on race day** stops the entry list (the round number and driver ids come
  from it, as they do when it is built by hand). The runner exits and takes the cluster down; put
  a hand-built entry list in `config/` and start the job again.
- **Workload Identity pool**: if setup step 7 is refused because the pool does not exist yet, run
  `make k8s-up` once and repeat step 7.
