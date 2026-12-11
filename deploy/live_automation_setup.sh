#!/usr/bin/env bash
# Race-day automation: the one-time Google Cloud setup of deploy/LIVE_AUTOMATION_SETUP.md, as one script.
#
#   bash deploy/live_automation_setup.sh preflight   read only: what exists today (changes nothing in GCP)
#   bash deploy/live_automation_setup.sh apply       steps 1 to 9 of the guide; safe to run again
#   bash deploy/live_automation_setup.sh rebuild     build the runner image again and point both jobs at it
#                                                    (no Owner needed: run it after a merge that changes the runner)
#   bash deploy/live_automation_setup.sh logs        save the last build and planner logs to logs/live-automation/
#   bash deploy/live_automation_setup.sh test        quick check (about 25 min, about $0.20):
#                                                    cluster up through Cloud Build, live folder mounted,
#                                                    planner dry run, cluster down through a Cloud Tasks timer
#
# Run it from a terminal where `gcloud auth list` shows an Owner of ac215-f1whylap.
# Every run writes its output to logs/live-automation/ (git ignored). No secret value is printed:
# the runner job's variables are listed by NAME only.
#
# Since MS5 the automation starts the live run only. It no longer creates or deletes the GKE
# cluster: a person does that (make k8s-up / k8s-down), and a cluster that is up shows the live
# race because its pods read the same bucket folder as Cloud Run. `apply` therefore leaves
# WHYLAP_K8S_TRIGGER off the two jobs, and removes it if an earlier run set it.
#
# Switches (environment variables):
#   CLUSTER_TIMERS=1  apply: the behaviour before MS5 - also set the k8s-up / k8s-down timers and let
#                     the runner delete the cluster when it stops. A cluster started by hand is then
#                     deleted after the next race as well.
#   FORCE=1     apply: change the runner job even while an execution is running
#               test:  run even though a GKE cluster already exists (the test ends with k8s-down!)
#   REBUILD=1   apply: build the runner image again even if the tag is already there
#   BRANCH=...  test:  the branch Cloud Build checks out (default: the branch you are on)

set -euo pipefail
SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"
cd "$(dirname "$SELF")/.."

PROJECT=ac215-f1whylap
REGION=us-east1
QUEUE=whylap-live
RUNNER_JOB=whylap-live-runner
PLANNER_JOB=whylap-live-planner
SCHEDULER_JOB=whylap-live-planner-weekly
TRIGGER=whylap-k8s
RUN_SERVICE=whylap-demo
DATA_BUCKET=ac215-f1whylap-data
STATE_BUCKET=ac215-f1whylap-pulumi-state
K8S_HOST=${K8S_HOST:-whylap.endpoints.$PROJECT.cloud.goog}
AUTO_SA=whylap-live-auto@$PROJECT.iam.gserviceaccount.com
BUILD_SA=whylap-k8s-builder@$PROJECT.iam.gserviceaccount.com
IMAGE_REPO=$REGION-docker.pkg.dev/$PROJECT/whylap/retrain
IMAGE=$IMAGE_REPO:live-auto

# Never stop to ask a question. A hidden question (for example "this API is not enabled, enable
# it?") would leave the script waiting for an answer nobody can see; with this gcloud answers no.
export CLOUDSDK_CORE_DISABLE_PROMPTS=1

TRIGGER_ID=""
TRIGGER_REGION=""
WI_GRANTED=""
WI_ERR=""

say() { printf '\n== %s\n' "$*"; }
note() { printf '   %s\n' "$*"; }
die() { printf '\nSTOPPED: %s\n' "$*" >&2; exit 1; }
g() { gcloud --project "$PROJECT" "$@"; }

# A service account made a few seconds ago is not always accepted in a binding yet: try again.
retry() {
  local n=$1 i=1
  shift
  until "$@"; do
    if [ "$i" -ge "$n" ]; then return 1; fi
    sleep 10
    i=$((i + 1))
  done
}

# ---------- small JSON readers (python3, standard library only) ----------

# The runner job, without the values of its variables (two of them are the OpenF1 login).
read -r -d '' PY_JOB <<'PY' || true
import json, sys
SHOW = {"DATA_ROOT", "WHYLAP_LIVE_ROOT", "WHYLAP_CONFIG_ROOT", "WHYLAP_TRACK_STAGE_ROOT", "WHYLAP_ARTIFACT_ROOT",
        "WHYLAP_CENTRELINE_ROOT", "WHYLAP_GCP_PROJECT", "WHYLAP_K8S_TRIGGER", "WHYLAP_K8S_TRIGGER_REGION",
        "WHYLAP_SESSION_KEY", "DVC_NO_ANALYTICS"}
job = json.load(sys.stdin)
task = job["spec"]["template"]["spec"]["template"]["spec"]
box = task["containers"][0]
print("   image:        ", box.get("image"))
print("   command:      ", box.get("command"))
print("   args:         ", box.get("args"))
print("   runs as:      ", task.get("serviceAccountName") or "(default compute account)")
print("   limits:       ", (box.get("resources") or {}).get("limits"))
print("   task timeout: ", task.get("timeoutSeconds"), "s   max retries:", task.get("maxRetries"))
for env in box.get("env") or []:
    shown = env.get("value") if env["name"] in SHOW else "<hidden>"
    print("   env:          ", env["name"], "=", shown)
for vol in task.get("volumes") or []:
    attrs = (vol.get("csi") or {}).get("volumeAttributes") or {}
    print("   volume:       ", vol.get("name"), attrs.get("bucketName"), "| options:", attrs.get("mountOptions"))
for mount in box.get("volumeMounts") or []:
    print("   mounted at:   ", mount.get("name"), "->", mount.get("mountPath"))
PY

# Which GitHub connection the existing triggers use: "gen1 OWNER NAME", "gen2 REPOSITORY REGION" or "none".
read -r -d '' PY_REPO <<'PY' || true
import json, sys
rows = json.load(sys.stdin) or []
answer = "none"
for row in rows:
    hub = row.get("github") or {}
    if hub.get("owner") and hub.get("name"):
        answer = "gen1 %s %s" % (hub["owner"], hub["name"])
        break
else:
    for row in rows:
        repo = (row.get("repositoryEventConfig") or {}).get("repository") or ""
        if "/locations/" in repo:
            answer = "gen2 %s %s" % (repo, repo.split("/locations/")[1].split("/")[0])
            break
print(answer)
PY

# Who may do what on a bucket: "role  member" lines for the members named in argv.
read -r -d '' PY_BUCKET <<'PY' || true
import json, sys
wanted = [w for w in sys.argv[1:] if w]
for binding in json.load(sys.stdin).get("bindings", []):
    for member in binding.get("members", []):
        if any(w in member for w in wanted) or member.startswith("project"):
            print("   %-34s %s" % (binding["role"], member))
PY

# ---------- facts every command needs ----------

discover() {
  command -v gcloud >/dev/null || die "gcloud is not on PATH"
  command -v python3 >/dev/null || die "python3 is not on PATH"
  ACCOUNT=$(gcloud config get-value account 2>/dev/null || true)
  [ -n "$ACCOUNT" ] || die "no gcloud login; run: gcloud auth login"
  PROJECT_NUMBER=$(g projects describe "$PROJECT" --format='value(projectNumber)')
  COMPUTE_SA=$PROJECT_NUMBER-compute@developer.gserviceaccount.com
  RUNNER_SA=$(g run jobs describe "$RUNNER_JOB" --region "$REGION" \
    --format='value(spec.template.spec.template.spec.serviceAccountName)')
  RUNNER_SA=${RUNNER_SA:-$COMPUTE_SA}
  WI_MEMBER="principal://iam.googleapis.com/projects/$PROJECT_NUMBER/locations/global/workloadIdentityPools/$PROJECT.svc.id.goog/subject/ns/whylap/sa/whylap-app"
}

find_trigger() {
  local r id
  for r in global "$REGION"; do
    id=$(g builds triggers describe "$TRIGGER" --region "$r" --format='value(id)' 2>/dev/null || true)
    if [ -n "$id" ]; then
      TRIGGER_ID=$id
      TRIGGER_REGION=$r
      return 0
    fi
  done
  return 1
}

running_executions() {
  g run jobs executions list --job "$1" --region "$REGION" \
    --format='value(metadata.name,status.runningCount)' 2>/dev/null | awk '$2 + 0 > 0 { print $1 }'
}

exists() { "$@" >/dev/null 2>&1; }

# Step 7. Fails until the project's GKE identity pool exists, which the first cluster creates.
grant_wi() {
  local policy
  policy=$(g storage buckets get-iam-policy "gs://$DATA_BUCKET" --format=json 2>/dev/null || true)
  case "$policy" in *"subject/ns/whylap/sa/whylap-app"*) WI_GRANTED=1; return 0 ;; esac
  if WI_ERR=$(g storage buckets add-iam-policy-binding "gs://$DATA_BUCKET" --member "$WI_MEMBER" \
    --role roles/storage.objectViewer 2>&1 >/dev/null); then
    WI_GRANTED=1
    note "step 7 granted: GKE pods (namespace whylap, account whylap-app) may read gs://$DATA_BUCKET"
    return 0
  fi
  return 1
}

# ---------- preflight ----------

cmd_preflight() {
  discover
  say "who and where"
  note "gcloud account: $ACCOUNT"
  note "project: $PROJECT ($PROJECT_NUMBER)"
  note "your roles: $(g projects get-iam-policy "$PROJECT" --flatten=bindings \
    --filter="bindings.members:user:$ACCOUNT" --format='value(bindings.role)' | tr '\n' ' ')"
  note "git: branch $(git rev-parse --abbrev-ref HEAD), commit $(git rev-parse --short HEAD), $(git status --short | wc -l | tr -d ' ') uncommitted file(s)"
  note "on GitHub: $(git rev-parse --short "origin/$(git rev-parse --abbrev-ref HEAD)" 2>/dev/null || echo 'branch not pushed')"

  say "APIs already on (of the five in step 1)"
  g services list --enabled --format='value(config.name)' |
    grep -E '^(cloudtasks|cloudscheduler|run|cloudbuild|container)\.googleapis\.com$' | sed 's/^/   /' || true

  say "runner job $RUNNER_JOB (variable values hidden)"
  g run jobs describe "$RUNNER_JOB" --region "$REGION" --format=json | python3 -c "$PY_JOB"
  note "executions running now: $(running_executions "$RUNNER_JOB" | tr '\n' ' ')"
  g run jobs executions list --job "$RUNNER_JOB" --region "$REGION" --limit 5 \
    --format='table(metadata.name,status.startTime,status.completionTime,status.runningCount,status.succeededCount,status.failedCount)' || true

  say "runner account $RUNNER_SA"
  note "project roles: $(g projects get-iam-policy "$PROJECT" --flatten=bindings \
    --filter="bindings.members:serviceAccount:$RUNNER_SA" --format='value(bindings.role)' | tr '\n' ' ')"
  note "on gs://$DATA_BUCKET (it must be able to create, replace and delete locks/*):"
  g storage buckets get-iam-policy "gs://$DATA_BUCKET" --format=json |
    python3 -c "$PY_BUCKET" "$RUNNER_SA" "whylap-app" "allUsers" || true

  say "Cloud Build triggers (step 6 copies the repository connection from one of these)"
  g builds triggers list --region global \
    --format='table(name,id,github.owner,github.name,repositoryEventConfig.repository,serviceAccount)' || true
  g builds triggers list --region "$REGION" \
    --format='table(name,id,github.owner,github.name,repositoryEventConfig.repository,serviceAccount)' 2>/dev/null || true

  say "what the automation would create, and whether it is there already"
  for sa in "$AUTO_SA" "$BUILD_SA"; do
    if exists g iam service-accounts describe "$sa"; then note "service account $sa: exists"; else note "service account $sa: not yet"; fi
  done
  if exists g tasks queues describe "$QUEUE" --location "$REGION"; then note "queue $QUEUE: exists"; else note "queue $QUEUE: not yet (or the Cloud Tasks API is still off)"; fi
  if find_trigger; then note "trigger $TRIGGER: exists ($TRIGGER_ID, $TRIGGER_REGION)"; else note "trigger $TRIGGER: not yet"; fi
  if exists g run jobs describe "$PLANNER_JOB" --region "$REGION"; then note "job $PLANNER_JOB: exists"; else note "job $PLANNER_JOB: not yet"; fi
  note "retrain image tags: $(g artifacts docker tags list "$IMAGE_REPO" --format='value(tag)' 2>/dev/null | tr '\n' ' ')"
  note "scheduler jobs in $REGION:"
  g scheduler jobs list --location "$REGION" --format='table(name.basename(),schedule,timeZone,state)' 2>/dev/null || true
  note "timers waiting in the queue:"
  g tasks list --queue "$QUEUE" --location "$REGION" --format='table(name.basename(),scheduleTime)' 2>/dev/null || true

  say "Kubernetes side"
  note "GKE clusters now (the test refuses to run while one exists):"
  g container clusters list --format='table(name,location,status,workloadIdentityConfig.workloadPool)' 2>/dev/null || true
  if exists g storage buckets describe "gs://$STATE_BUCKET"; then note "Pulumi state bucket: exists"; else note "Pulumi state bucket: MISSING (run make k8s-init)"; fi
  note "release (Cloud Run $RUN_SERVICE): $(g run services describe "$RUN_SERVICE" --region "$REGION" \
    --format='value(spec.template.spec.containers[0].image,status.url)' 2>/dev/null | tr '\t' ' ')"
  note "newest live folders in the bucket:"
  g storage ls "gs://$DATA_BUCKET/live/" 2>/dev/null | tail -4 | sed 's/^/     /' || true
  say "preflight done (nothing was changed)"
}

# ---------- apply: steps 1 to 9 ----------

bind_project() {
  retry 6 g projects add-iam-policy-binding "$PROJECT" --member "serviceAccount:$1" --role "$2" --condition=None --quiet >/dev/null
  note "project: $2 -> $1"
}
bind_sa() { # who may act as which account
  retry 6 g iam service-accounts add-iam-policy-binding "$2" --member "serviceAccount:$1" --role roles/iam.serviceAccountUser --quiet >/dev/null
  note "may act as $2 -> $1"
}
bind_queue() {
  retry 6 g tasks queues add-iam-policy-binding "$QUEUE" --location "$REGION" --member "serviceAccount:$1" --role "$2" --quiet >/dev/null
  note "queue $QUEUE: $2 -> $1"
}

cmd_apply() {
  discover
  say "step 1: APIs"
  g services enable cloudtasks.googleapis.com cloudscheduler.googleapis.com run.googleapis.com \
    cloudbuild.googleapis.com container.googleapis.com

  say "step 2: the timer queue"
  if exists g tasks queues describe "$QUEUE" --location "$REGION"; then
    note "queue $QUEUE exists"
  else
    retry 6 g tasks queues create "$QUEUE" --location "$REGION" \
      --max-attempts=3 --min-backoff=60s --max-concurrent-dispatches=5
  fi

  say "step 3: the two service accounts and what they may do (runner account: $RUNNER_SA)"
  exists g iam service-accounts describe "$AUTO_SA" ||
    g iam service-accounts create whylap-live-auto --display-name "WhyLap race-day timers"
  exists g iam service-accounts describe "$BUILD_SA" ||
    g iam service-accounts create whylap-k8s-builder --display-name "WhyLap make k8s-up/down"
  # whylap-live-auto: create timers, have them act as itself, start the runner, start the k8s build
  bind_queue "$AUTO_SA" roles/cloudtasks.enqueuer
  bind_sa "$AUTO_SA" "$AUTO_SA"
  retry 6 g run jobs add-iam-policy-binding "$RUNNER_JOB" --region "$REGION" \
    --member "serviceAccount:$AUTO_SA" --role roles/run.jobsExecutorWithOverrides --quiet >/dev/null
  note "job $RUNNER_JOB: roles/run.jobsExecutorWithOverrides -> $AUTO_SA"
  bind_project "$AUTO_SA" roles/cloudbuild.builds.editor
  bind_sa "$AUTO_SA" "$BUILD_SA"
  # the runner: re-arms a moved race (create and delete timers) and takes the cluster down
  bind_queue "$RUNNER_SA" roles/cloudtasks.enqueuer
  bind_queue "$RUNNER_SA" roles/cloudtasks.taskDeleter
  bind_sa "$RUNNER_SA" "$AUTO_SA"
  bind_project "$RUNNER_SA" roles/cloudbuild.builds.editor
  bind_sa "$RUNNER_SA" "$BUILD_SA"
  # whylap-k8s-builder: what `make k8s-up/down` needs
  bind_project "$BUILD_SA" roles/container.admin
  bind_project "$BUILD_SA" roles/run.viewer
  # Missing from the guide. Pulumi's node pool step reads the machines' instance groups, and the
  # first cluster build stopped there: "Required 'compute.instanceGroupManagers.list' permission".
  # Read only: this role cannot create, change or delete anything.
  bind_project "$BUILD_SA" roles/compute.viewer
  bind_project "$BUILD_SA" roles/logging.logWriter
  retry 6 g storage buckets add-iam-policy-binding "gs://$STATE_BUCKET" \
    --member "serviceAccount:$BUILD_SA" --role roles/storage.objectAdmin >/dev/null
  note "gs://$STATE_BUCKET: roles/storage.objectAdmin -> $BUILD_SA"
  bind_sa "$BUILD_SA" "$COMPUTE_SA"

  say "step 4: the runner image ($IMAGE)"
  local tags
  tags=" $(g artifacts docker tags list "$IMAGE_REPO" --format='value(tag)' 2>/dev/null | tr '\n' ' ') "
  if [ "${REBUILD:-}" != 1 ] && [ "${tags#* live-auto }" != "$tags" ]; then
    note "tag live-auto exists; kept. After merging to main, build it again: bash $0 rebuild"
  else
    g builds submit --config cloudbuild.retrain.yaml --ignore-file .gcloudignore.retrain \
      --substitutions="_TAG=live-auto,_COMMIT=$(git rev-parse HEAD)" .
  fi

  say "step 6: the $TRIGGER Cloud Build trigger"
  # The repository is connected to Cloud Build in one region only (us-east1, where
  # whylap-main-deploy lives). A trigger made anywhere else, as the guide's step 6 does (global),
  # is created without complaint and then fails every run with "Couldn't read commit". So the
  # trigger is made in the region of the working one, and the same way: a GitHub trigger, with a
  # branch pattern no branch has. A push never starts it; a timer, the runner or a person does.
  if find_trigger && [ -n "$(g builds triggers describe "$TRIGGER" --region "$TRIGGER_REGION" --format='value(sourceToBuild.uri)')" ]; then
    note "replacing the manual-type trigger $TRIGGER_ID, which cannot be run"
    g builds triggers delete "$TRIGGER" --region "$TRIGGER_REGION"
  fi
  if find_trigger; then
    note "trigger exists: $TRIGGER_ID ($TRIGGER_REGION)"
  else
    local found gen a b where="$REGION"
    found=$(g builds triggers list --region "$REGION" --format=json 2>/dev/null | python3 -c "$PY_REPO")
    if [ "$found" = none ]; then
      where=global
      found=$(g builds triggers list --region global --format=json 2>/dev/null | python3 -c "$PY_REPO")
    fi
    read -r gen a b <<<"$found"
    case "$gen" in
      gen1)
        g builds triggers create github --name "$TRIGGER" --region "$where" \
          --repo-owner "$a" --repo-name "$b" --branch-pattern '^only-run-by-hand-or-by-timer$' \
          --build-config cloudbuild.k8s.yaml --substitutions _ACTION=up \
          --service-account "projects/$PROJECT/serviceAccounts/$BUILD_SA"
        ;;
      gen2)
        g builds triggers create manual --name "$TRIGGER" --region "$b" \
          --repository "$a" --branch main \
          --build-config cloudbuild.k8s.yaml --substitutions _ACTION=up \
          --service-account "projects/$PROJECT/serviceAccounts/$BUILD_SA"
        ;;
      *) die "no existing trigger shows which GitHub connection to copy; create $TRIGGER by hand (guide, step 6)" ;;
    esac
    find_trigger || die "the trigger was created but cannot be read back"
    note "trigger created: $TRIGGER_ID ($TRIGGER_REGION)"
  fi
  # With WHYLAP_K8S_TRIGGER set, the planner adds the two cluster timers and the runner deletes the
  # cluster when it stops (scripts/gcp_rest.py: "empty = no cluster steps"). Off unless asked for.
  local envs="WHYLAP_GCP_PROJECT=$PROJECT"
  local drop=(--remove-env-vars "WHYLAP_K8S_TRIGGER,WHYLAP_K8S_TRIGGER_REGION")
  if [ "${CLUSTER_TIMERS:-}" = 1 ]; then
    envs="$envs,WHYLAP_K8S_TRIGGER=$TRIGGER_ID,WHYLAP_K8S_TRIGGER_REGION=$TRIGGER_REGION"
    drop=()
    note "CLUSTER_TIMERS=1: the automation will create the cluster before each race and delete it after"
  else
    note "cluster timers: off (the automation starts the live run only; CLUSTER_TIMERS=1 turns them on)"
  fi

  say "step 5: point the runner job at auto"
  local now_image now_command busy
  now_image=$(g run jobs describe "$RUNNER_JOB" --region "$REGION" --format='value(spec.template.spec.template.spec.containers[0].image)')
  now_command=$(g run jobs describe "$RUNNER_JOB" --region "$REGION" --format='value(spec.template.spec.template.spec.containers[0].command)')
  busy=$(running_executions "$RUNNER_JOB" | tr '\n' ' ')
  case "$now_image" in
    *"/retrain"*) ;;
    *) die "the runner job's image is not a retrain image ($now_image); not changing it" ;;
  esac
  if [ -n "$busy" ] && [ "${FORCE:-}" != 1 ]; then
    note "SKIPPED: an execution is running ($busy). Changing the job now would not stop it, but a"
    note "restart by hand during this race would get the new command. Run apply again afterwards."
    RUNNER_SKIPPED=1
  else
    case "$now_command" in
      *live_job.sh*) note "the job already runs scripts/live_job.sh; settings applied again" ;;
      *)
        local before="$HOME/whylap-runner-before-$(date -u +%Y%m%d_%H%M%S).yaml"
        (umask 077 && g run jobs describe "$RUNNER_JOB" --region "$REGION" --format export >"$before")
        note "undo file (holds the OpenF1 login, keep it out of git): $before"
        ;;
    esac
    g run jobs update "$RUNNER_JOB" --region "$REGION" --image "$IMAGE" \
      --command sh,scripts/live_job.sh --args="" --task-timeout 5h --max-retries 0 \
      --update-env-vars "$envs" ${drop[@]+"${drop[@]}"}
  fi

  say "step 7: let the GKE pods read the live race files"
  if grant_wi; then
    note "granted"
  else
    note "not yet: $(printf '%s' "$WI_ERR" | tail -1)"
    note "Expected before the first cluster with Workload Identity exists. '$0 test' grants it"
    note "as soon as the cluster is there."
  fi

  say "step 8: the weekly planner job"
  local verb=create
  if exists g run jobs describe "$PLANNER_JOB" --region "$REGION"; then verb=update; fi
  g run jobs "$verb" "$PLANNER_JOB" --region "$REGION" --image "$IMAGE" \
    --command python --args scripts/live_planner.py --service-account "$AUTO_SA" \
    --cpu 1 --memory 512Mi --task-timeout 10m --max-retries 1 --set-env-vars "$envs"
  retry 6 g run jobs add-iam-policy-binding "$PLANNER_JOB" --region "$REGION" \
    --member "serviceAccount:$AUTO_SA" --role roles/run.invoker --quiet >/dev/null
  note "job $PLANNER_JOB: roles/run.invoker -> $AUTO_SA"

  say "step 9: every Monday at 10:00 UTC"
  if exists g scheduler jobs describe "$SCHEDULER_JOB" --location "$REGION"; then
    note "scheduler job exists: $(g scheduler jobs describe "$SCHEDULER_JOB" --location "$REGION" --format='value(schedule,state)' | tr '\t' ' ')"
  else
    g scheduler jobs create http "$SCHEDULER_JOB" --location "$REGION" \
      --schedule "0 10 * * MON" --time-zone UTC \
      --uri "https://run.googleapis.com/v2/projects/$PROJECT/locations/$REGION/jobs/$PLANNER_JOB:run" \
      --http-method POST --oauth-service-account-email "$AUTO_SA"
  fi

  say "apply done"
  note "trigger id: $TRIGGER_ID ($TRIGGER_REGION)"
  [ -z "${RUNNER_SKIPPED:-}" ] || note "REMINDER: step 5 (runner job) was skipped; run apply again after the race"
  [ -n "$WI_GRANTED" ] || note "REMINDER: step 7 is still open; '$0 test' closes it"
  note "The timers build branch main: merge this branch before the first timer fires,"
  note "then build the runner image from main: bash $0 rebuild (an Editor can run that)."
}

# ---------- rebuild: the routine part, no Owner needed ----------

# After a merge that changes the runner's code: build the image again and point both jobs at it.
# Touches no permissions, so an Editor can run it (`apply` cannot: its step 3 sets IAM policies).
cmd_rebuild() {
  discover
  local digest target job
  say "build the runner image from this checkout ($(git rev-parse --abbrev-ref HEAD) at $(git rev-parse --short HEAD))"
  if [ -n "$(git status --short -- scripts src deploy/race_laps.json Dockerfile.retrain)" ]; then
    note "WARNING: uncommitted changes under scripts/ or src/ go into the image too"
  fi
  g builds submit --config cloudbuild.retrain.yaml --ignore-file .gcloudignore.retrain \
    --substitutions="_TAG=live-auto,_COMMIT=$(git rev-parse HEAD)" .

  say "point both jobs at exactly that image"
  # By digest, so there is no doubt which build a job runs; the tag alone could mean an older one.
  digest=$(g artifacts docker images describe "$IMAGE" --format='value(image_summary.digest)' 2>/dev/null || true)
  target=$IMAGE
  if [ -n "$digest" ]; then target="$IMAGE_REPO@$digest"; fi
  for job in "$RUNNER_JOB" "$PLANNER_JOB"; do
    g run jobs update "$job" --region "$REGION" --image "$target" >/dev/null
    note "$job -> $target"
  done
  if [ -n "$(running_executions "$RUNNER_JOB")" ]; then
    note "an execution is running now: it keeps the old image; the next start uses the new one"
  fi
  say "rebuild done"
}

# ---------- test ----------

run_trigger() { # up | down  ->  build id
  # By commit: exactly what is on GitHub for this branch, whatever the branch is called.
  g builds triggers run "$TRIGGER" --region "$TRIGGER_REGION" --sha "$SHA" \
    --substitutions "_ACTION=$1" --format='value(metadata.build.id)'
}

wait_build() { # build id, [grant]: also grants step 7 while waiting
  local id=$1 grant=${2:-} status="" i=0
  while [ "$i" -lt 105 ]; do
    if [ -n "$grant" ] && [ -z "$WI_GRANTED" ]; then grant_wi || true; fi
    status=$(g builds describe "$id" --region "$TRIGGER_REGION" --format='value(status)' 2>/dev/null || true)
    case "$status" in
      SUCCESS)
        note "build $id: SUCCESS"
        return 0
        ;;
      FAILURE | TIMEOUT | CANCELLED | INTERNAL_ERROR | EXPIRED)
        note "build $id: $status"
        return 1
        ;;
    esac
    sleep 20
    i=$((i + 1))
    if [ $((i % 6)) -eq 0 ]; then note "... build $id: ${status:-starting} ($((i / 3)) min)"; fi
  done
  note "build $id: still ${status:-unknown} after 35 min"
  return 1
}

clusters() { g container clusters list --format='value(name,location)' 2>/dev/null || true; }

cmd_test() {
  discover
  find_trigger || die "trigger $TRIGGER does not exist; run: bash $0 apply"
  BRANCH=${BRANCH:-$(git rev-parse --abbrev-ref HEAD)}
  local failed=0 up_id down_id task url body latest i name zone ip pod
  SHA=$(git rev-parse "origin/$BRANCH" 2>/dev/null || git rev-parse HEAD)

  say "before starting"
  if [ "$(git rev-parse HEAD)" != "$(git rev-parse "origin/$BRANCH" 2>/dev/null || true)" ]; then
    note "WARNING: GitHub's $BRANCH is not at your commit; Cloud Build tests what is on GitHub"
  fi
  if [ -n "$(clusters)" ] && [ "${FORCE:-}" != 1 ]; then
    die "a GKE cluster already exists ($(clusters | tr '\t\n' '  ')). This test ends with k8s-down, which would delete it. Not touching it."
  fi
  trap 'printf "\nInterrupted. If a cluster was left up: make k8s-down\n"; exit 130' INT

  say "a. cluster up through Cloud Build (branch $BRANCH at $SHA, about 10 to 15 min)"
  up_id=$(run_trigger up)
  note "build $up_id   https://console.cloud.google.com/cloud-build/builds;region=$TRIGGER_REGION/$up_id?project=$PROJECT"
  if wait_build "$up_id" grant; then
    read -r name zone <<<"$(clusters | head -1)"
    g container clusters get-credentials "$name" --zone "$zone" >/dev/null 2>&1 || true
    if command -v kubectl >/dev/null; then
      kubectl get pods -n whylap -o wide || failed=1
      pod=$(kubectl get pods -n whylap -l app=whylap-app -o jsonpath='{.items[0].metadata.name}' 2>/dev/null || true)
      note "containers in one pod (expect app and gke-gcsfuse-sidecar): $(kubectl get pod "$pod" -n whylap \
        -o jsonpath='{.spec.initContainers[*].name} {.spec.containers[*].name}' 2>/dev/null || true)"
      note "live folders the pod sees:"
      kubectl exec -n whylap "$pod" -c app -- sh -c 'ls /live-share/live | tail -4' | sed 's/^/     /' || failed=1
      note "live folders in the bucket:"
      g storage ls "gs://$DATA_BUCKET/live/" | tail -4 | sed 's/^/     /' || true
      # Since MS5 the entry is a Gateway with HTTPS on a fixed name (k8s/gateway.yaml)
      ip=$(kubectl get gateway whylap -n whylap -o jsonpath='{.status.addresses[0].value}' 2>/dev/null || true)
      if [ -n "$ip" ]; then
        note "GKE address: https://$K8S_HOST (load balancer $ip)"
        note "  /healthz          -> HTTP $(curl -s -o /dev/null -m 15 -w '%{http_code}' "https://$K8S_HOST/healthz" || true)"
        note "  /api/live/status  -> HTTP $(curl -s -o /dev/null -m 15 -w '%{http_code}' "https://$K8S_HOST/api/live/status" || true) (401 = up, asks for the demo password)"
        note "  (000 = no HTTPS yet: the certificate is still being issued, make k8s-cert-status)"
      fi
    else
      note "kubectl is not installed here: skipped the look inside the pods"
    fi
  else
    failed=1
    note "last lines of the build log (the end of a log reaches Cloud Logging about a minute late):"
    sleep 60
    g builds log "$up_id" --region "$TRIGGER_REGION" 2>/dev/null | tail -60 || true
    if [ -z "$WI_GRANTED" ]; then note "step 7 could not be granted: $(printf '%s' "$WI_ERR" | tail -1)"; fi
    if [ -z "$(clusters)" ]; then
      say "result"
      note "the up build failed before any cluster existed; nothing is left running"
      note "STOPPED HERE (the planner and timer checks are skipped until the build works)"
      exit 1
    fi
  fi

  say "b. planner dry run through the deployed job (prints timers, creates none)"
  if g run jobs execute "$PLANNER_JOB" --region "$REGION" --args scripts/live_planner.py,--dry-run --wait; then
    sleep 15
    g logging read "resource.type=\"cloud_run_job\" AND resource.labels.job_name=\"$PLANNER_JOB\"" \
      --freshness 3m --limit 30 --order asc --format='value(textPayload)' | sed 's/^/     /' || true
  else
    failed=1
    note "the dry run failed. During a live session OpenF1 answers 401 to a caller without a login,"
    note "and the planner has none by design: if a session is on right now, try again later."
    g logging read "resource.type=\"cloud_run_job\" AND resource.labels.job_name=\"$PLANNER_JOB\"" \
      --freshness 15m --limit 15 --format='value(textPayload)' | sed 's/^/     /' || true
  fi

  say "c. cluster down through a Cloud Tasks timer (the path a race-day timer takes)"
  task="selftest-k8s-down-$(date -u +%Y%m%d%H%M%S)"
  url="https://cloudbuild.googleapis.com/v1/projects/$PROJECT/locations/$TRIGGER_REGION/triggers/$TRIGGER_ID:run"
  body=$(printf '{"source":{"commitSha":"%s","substitutions":{"_ACTION":"down"}}}' "$SHA")
  down_id=""
  if g tasks create-http-task "$task" --queue "$QUEUE" --location "$REGION" --url "$url" --method POST \
    --header "Content-Type: application/json" --body-content "$body" \
    --oauth-service-account-email "$AUTO_SA" >/dev/null; then
    note "timer $task created; it acts as $AUTO_SA"
    i=0
    while [ "$i" -lt 12 ]; do
      sleep 15
      latest=$(g builds list --region "$TRIGGER_REGION" --filter="buildTriggerId=$TRIGGER_ID" \
        --sort-by='~createTime' --limit 1 --format='value(id)' 2>/dev/null || true)
      if [ -n "$latest" ] && [ "$latest" != "$up_id" ]; then
        down_id=$latest
        break
      fi
      i=$((i + 1))
    done
  fi
  if [ -n "$down_id" ]; then
    note "the timer started build $down_id"
    wait_build "$down_id" || failed=1
  else
    failed=1
    note "the timer did not start a build within 3 min:"
    g tasks describe "$task" --queue "$QUEUE" --location "$REGION" \
      --format='yaml(dispatchCount,responseCount,lastAttempt)' 2>/dev/null || true
    g tasks delete "$task" --queue "$QUEUE" --location "$REGION" --quiet >/dev/null 2>&1 || true
    note "taking the cluster down directly instead"
    down_id=$(run_trigger down) && wait_build "$down_id" || true
  fi

  say "result"
  if [ -n "$(clusters)" ]; then
    failed=1
    note "A CLUSTER IS STILL UP ($(clusters | tr '\t\n' '  ')) and costs money. Run: make k8s-down"
  else
    note "no GKE cluster left"
  fi
  if [ -n "$WI_GRANTED" ]; then
    note "step 7 (pods may read the bucket): granted"
  else
    failed=1
    note "step 7: NOT granted: $(printf '%s' "$WI_ERR" | tail -1)"
  fi
  if [ "$failed" -eq 0 ]; then note "ALL CHECKS PASSED"; else note "SOME CHECKS FAILED (see above)"; exit 1; fi
}

# ---------- logs: save what the last builds and planner runs said, for reading afterwards ----------

cmd_logs() {
  discover
  find_trigger || die "trigger $TRIGGER does not exist"
  local id status action
  say "the last three $TRIGGER builds"
  g builds list --region "$TRIGGER_REGION" --filter="buildTriggerId=$TRIGGER_ID" --sort-by='~createTime' --limit 3 \
    --format='value(id,status,substitutions._ACTION)' | while read -r id status action; do
    # Straight from Cloud Logging: `gcloud builds log` returned only the first minute of these builds.
    g logging read "resource.type=\"build\" AND resource.labels.build_id=\"$id\"" --freshness 12h \
      --limit 5000 --order asc --format='value(textPayload)' >"logs/live-automation/build_${action}_${id}.log" 2>&1 || true
    note "$action $status -> logs/live-automation/build_${action}_${id}.log"
  done
  say "the planner job, last 3 hours"
  g logging read "resource.type=\"cloud_run_job\" AND resource.labels.job_name=\"$PLANNER_JOB\"" \
    --freshness 3h --limit 200 --order asc --format='value(timestamp,textPayload,jsonPayload.message)' \
    >logs/live-automation/planner.log 2>&1 || true
  note "$(wc -l <logs/live-automation/planner.log | tr -d ' ') line(s) -> logs/live-automation/planner.log"
  g run jobs executions list --job "$PLANNER_JOB" --region "$REGION" --limit 4 \
    --format='table(metadata.name,status.startTime,status.completionTime,status.succeededCount,status.failedCount)' || true
}

# ---------- entry point ----------

cmd=${1:-}
case "$cmd" in
  preflight | apply | rebuild | test | logs) ;;
  *)
    sed -n '2,21p' "$SELF" | sed 's/^# \{0,1\}//'
    exit 2
    ;;
esac
mkdir -p logs/live-automation
LOG=logs/live-automation/${cmd}_$(date -u +%Y%m%d_%H%M%S).log
exec > >(tee "$LOG") 2>&1
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] $0 $cmd   (log: $LOG)"
"cmd_$cmd"
