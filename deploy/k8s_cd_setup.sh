#!/usr/bin/env bash
# Continuous deployment and the fixed HTTPS name: the one-time Google Cloud setup of
# deploy/K8S_CD_SETUP.md, as one script.
#
#   bash deploy/k8s_cd_setup.sh preflight        read only: what exists today (changes nothing)
#   bash deploy/k8s_cd_setup.sh apply            steps 1 to 6 of the guide; safe to run again
#   bash deploy/k8s_cd_setup.sh switch-trigger   step 7, after deploy.yml is on main: says how to make the
#                                                GitHub Actions deploy the only thing that starts the Cloud
#                                                Build (two clicks in the console), and checks it was done
#   bash deploy/k8s_cd_setup.sh unswitch-trigger the same for the undo: a push to main starts the build again
#
# Run it from a terminal where `gcloud auth list` shows an Owner of ac215-f1whylap (steps 3 to 5 set
# permissions). No secret value is printed: job variables are listed by NAME only.

set -euo pipefail
cd "$(dirname "$0")/.."

PROJECT=ac215-f1whylap
REGION=us-east1
REPO=yunpeng-cui/ac215_F1WhyLap                 # the only repository that may sign in
HOST=${K8S_HOST:-whylap.endpoints.$PROJECT.cloud.goog}
MAIN_TRIGGER=whylap-main-deploy
K8S_TRIGGER=whylap-k8s
RUNNER_JOB=whylap-live-runner
PLANNER_JOB=whylap-live-planner
SCHEDULER_JOB=whylap-live-planner-weekly
POOL=github                                     # Workload Identity pool: "who may come in from outside"
PROVIDER=whylap-repo                            # ... and the rule: GitHub Actions of REPO, branch main
DEPLOY_SA=whylap-gh-deployer@$PROJECT.iam.gserviceaccount.com
BUILD_SA=whylap-k8s-builder@$PROJECT.iam.gserviceaccount.com
PIPELINE_SA=whylap-pipeline@$PROJECT.iam.gserviceaccount.com
AUTO_PATTERN='^main$'                           # the trigger starts on every push to main
MANUAL_PATTERN='^only-started-by-github-actions$' # a branch nobody has: only `triggers run` starts it

export CLOUDSDK_CORE_DISABLE_PROMPTS=1

say() { printf '\n== %s\n' "$*"; }
note() { printf '   %s\n' "$*"; }
die() { printf '\nSTOPPED: %s\n' "$*" >&2; exit 1; }
g() { gcloud --project "$PROJECT" "$@"; }
exists() { "$@" >/dev/null 2>&1; }
retry() { # a service account made a few seconds ago is not always accepted in a binding yet
  local n=$1 i=1
  shift
  until "$@"; do
    [ "$i" -lt "$n" ] || return 1
    i=$((i + 1))
    sleep 5
  done
}

PROJECT_NUMBER=""
discover() {
  command -v gcloud >/dev/null || die "gcloud is not installed"
  PROJECT_NUMBER=$(g projects describe "$PROJECT" --format='value(projectNumber)') ||
    die "cannot read project $PROJECT; run: gcloud auth login"
}
provider_name() { echo "projects/$PROJECT_NUMBER/locations/global/workloadIdentityPools/$POOL/providers/$PROVIDER"; }

job_env_names() { # the NAMES of a job's variables, never the values
  g run jobs describe "$1" --region "$REGION" \
    --format='value(spec.template.spec.template.spec.containers[0].env[].name)' 2>/dev/null | tr ';' ' '
}
trigger_pattern() {
  g builds triggers describe "$MAIN_TRIGGER" --region "$REGION" --format='value(github.push.branch)' 2>/dev/null || true
}
roles_of() {
  g projects get-iam-policy "$PROJECT" --flatten=bindings \
    --filter="bindings.members:serviceAccount:$1" --format='value(bindings.role)' | tr '\n' ' '
}

# ---------- preflight ----------

cmd_preflight() {
  discover
  say "who and where"
  note "gcloud account: $(gcloud config get-value account 2>/dev/null)"
  note "project: $PROJECT ($PROJECT_NUMBER)"
  note "git: branch $(git rev-parse --abbrev-ref HEAD), commit $(git rev-parse --short HEAD)"

  say "which platform is on"
  bash deploy/platforms.sh status || true

  say "APIs (step 1)"
  g services list --enabled --format='value(config.name)' |
    grep -E '^(iamcredentials|sts|servicemanagement|servicecontrol|endpoints|certificatemanager|artifactregistry)\.googleapis\.com$' |
    sed 's/^/   on: /' || true

  say "the fixed name and its certificate (step 2)"
  if exists g endpoints services describe "$HOST"; then note "name $HOST: exists"; else note "name $HOST: not yet"; fi
  note "certificate whylap-cert: $(g certificate-manager certificates describe whylap-cert --format='value(managed.state)' 2>/dev/null || echo 'not yet')"
  if exists g certificate-manager maps describe whylap-certmap; then note "map whylap-certmap: exists"; else note "map whylap-certmap: not yet"; fi

  say "service accounts (steps 3 and 4)"
  for sa in "$BUILD_SA" "$PIPELINE_SA" "$DEPLOY_SA"; do
    if exists g iam service-accounts describe "$sa"; then note "$sa: $(roles_of "$sa")"; else note "$sa: not yet"; fi
  done

  say "sign-in from GitHub without a key (step 5)"
  if exists g iam workload-identity-pools describe "$POOL" --location global; then note "pool $POOL: exists"; else note "pool $POOL: not yet"; fi
  if exists g iam workload-identity-pools providers describe "$PROVIDER" --location global --workload-identity-pool "$POOL"; then
    note "provider $PROVIDER: $(g iam workload-identity-pools providers describe "$PROVIDER" --location global \
      --workload-identity-pool "$POOL" --format='value(attributeCondition)')"
  else
    note "provider $PROVIDER: not yet"
  fi

  say "race days (step 6): the live run stays automatic, the cluster is started and stopped by a person"
  for job in "$PLANNER_JOB" "$RUNNER_JOB"; do
    case " $(job_env_names "$job") " in
      *" WHYLAP_K8S_TRIGGER "*) note "$job: WHYLAP_K8S_TRIGGER is SET -> the automation still creates and deletes the cluster" ;;
      *) note "$job: no WHYLAP_K8S_TRIGGER -> the automation leaves the cluster alone" ;;
    esac
  done
  note "weekly planner: $(g scheduler jobs describe "$SCHEDULER_JOB" --location "$REGION" --format='value(state)' 2>/dev/null || echo 'not found') (ENABLED = live runs start by themselves)"

  say "Cloud Build triggers (step 7)"
  g builds triggers list --region "$REGION" \
    --format='table(name,github.push.branch,filename,serviceAccount.basename())' 2>/dev/null || true
  case "$(trigger_pattern)" in
    "$MANUAL_PATTERN") note "$MAIN_TRIGGER: started only by the GitHub Actions deploy" ;;
    *) note "$MAIN_TRIGGER: still starts on every push to main (switch-trigger changes that)" ;;
  esac
  say "preflight done (nothing was changed)"
}

# ---------- apply ----------

bind_project() {
  retry 6 g projects add-iam-policy-binding "$PROJECT" --member "serviceAccount:$1" --role "$2" --condition=None --quiet >/dev/null
  note "project: $2 -> ${1%%@*}"
}
bind_sa() { # bind_sa <who> <account they may act as>
  retry 6 g iam service-accounts add-iam-policy-binding "$2" --member "serviceAccount:$1" \
    --role roles/iam.serviceAccountUser --quiet >/dev/null
  note "may act as ${2%%@*} -> ${1%%@*}"
}

cmd_apply() {
  discover
  exists g iam service-accounts describe "$BUILD_SA" ||
    die "$BUILD_SA does not exist; the race-day setup creates it: bash deploy/live_automation_setup.sh apply"
  exists g builds triggers describe "$K8S_TRIGGER" --region "$REGION" ||
    die "the trigger $K8S_TRIGGER does not exist; the race-day setup creates it: bash deploy/live_automation_setup.sh apply"

  say "step 1: APIs (turning one on costs nothing)"
  g services enable iamcredentials.googleapis.com sts.googleapis.com artifactregistry.googleapis.com

  say "step 2: the fixed name $HOST and its certificate"
  WHYLAP_PROJECT=$PROJECT K8S_HOST=$HOST bash deploy/platforms.sh edge-init

  say "step 3: what the cluster builder (whylap-k8s-builder) needs in addition"
  bind_project "$BUILD_SA" roles/artifactregistry.reader     # find the image tagged `release`
  bind_project "$BUILD_SA" roles/certificatemanager.viewer   # report the certificate's state
  bind_project "$BUILD_SA" roles/serviceusage.serviceUsageViewer
  # Point the name at the Gateway and park it again: allowed on this one name only
  retry 6 g endpoints services add-iam-policy-binding "$HOST" \
    --member "serviceAccount:$BUILD_SA" --role roles/servicemanagement.admin --quiet >/dev/null
  note "name $HOST: roles/servicemanagement.admin -> whylap-k8s-builder"

  say "step 4: the account GitHub Actions signs in as (whylap-gh-deployer)"
  exists g iam service-accounts describe "$DEPLOY_SA" ||
    g iam service-accounts create whylap-gh-deployer --display-name "WhyLap deploy from GitHub Actions"
  bind_project "$DEPLOY_SA" roles/cloudbuild.builds.editor   # start the two builds and read their result
  bind_project "$DEPLOY_SA" roles/logging.viewer             # print their logs on the Actions page
  bind_project "$DEPLOY_SA" roles/run.viewer                 # is Cloud Run on, and which image does it serve
  bind_project "$DEPLOY_SA" roles/container.viewer           # is there a cluster, and did the rollout finish
  bind_sa "$DEPLOY_SA" "$PIPELINE_SA"                        # the build of $MAIN_TRIGGER runs as whylap-pipeline
  bind_sa "$DEPLOY_SA" "$BUILD_SA"                           # the build of $K8S_TRIGGER runs as whylap-k8s-builder

  say "step 5: sign-in from GitHub without a key (Workload Identity Federation)"
  exists g iam workload-identity-pools describe "$POOL" --location global ||
    g iam workload-identity-pools create "$POOL" --location global --display-name "GitHub Actions"
  local condition="assertion.repository=='$REPO' && assertion.ref=='refs/heads/main'"
  local mapping="google.subject=assertion.sub,attribute.repository=assertion.repository,attribute.ref=assertion.ref"
  if exists g iam workload-identity-pools providers describe "$PROVIDER" --location global --workload-identity-pool "$POOL"; then
    g iam workload-identity-pools providers update-oidc "$PROVIDER" --location global --workload-identity-pool "$POOL" \
      --attribute-mapping "$mapping" --attribute-condition "$condition" >/dev/null
    note "provider $PROVIDER exists; rule applied again"
  else
    g iam workload-identity-pools providers create-oidc "$PROVIDER" --location global --workload-identity-pool "$POOL" \
      --display-name "WhyLap repository, main" --issuer-uri "https://token.actions.githubusercontent.com" \
      --attribute-mapping "$mapping" --attribute-condition "$condition"
  fi
  note "who may sign in: GitHub Actions of $REPO running for refs/heads/main, nobody else"
  retry 6 g iam service-accounts add-iam-policy-binding "$DEPLOY_SA" --role roles/iam.workloadIdentityUser \
    --member "principalSet://iam.googleapis.com/projects/$PROJECT_NUMBER/locations/global/workloadIdentityPools/$POOL/attribute.repository/$REPO" \
    --quiet >/dev/null
  note "they become: whylap-gh-deployer"

  say "step 6: race days - the automation no longer creates or deletes the cluster"
  local job
  for job in "$PLANNER_JOB" "$RUNNER_JOB"; do
    if ! exists g run jobs describe "$job" --region "$REGION"; then
      note "$job: not found (race-day automation not set up); nothing to do"
      continue
    fi
    case " $(job_env_names "$job") " in
      *" WHYLAP_K8S_TRIGGER "*)
        g run jobs update "$job" --region "$REGION" \
          --remove-env-vars WHYLAP_K8S_TRIGGER,WHYLAP_K8S_TRIGGER_REGION >/dev/null
        note "$job: WHYLAP_K8S_TRIGGER removed"
        ;;
      *) note "$job: already without WHYLAP_K8S_TRIGGER" ;;
    esac
  done
  note "The weekly planner and the runner timer are untouched: live runs still start by themselves."

  say "apply done. Two things are left, both by hand:"
  note "a. The two repository variables (they are names, not secrets). With the GitHub CLI:"
  note "     gh variable set GCP_WORKLOAD_IDENTITY_PROVIDER --repo $REPO --body '$(provider_name)'"
  note "     gh variable set GCP_DEPLOY_SERVICE_ACCOUNT --repo $REPO --body '$DEPLOY_SA'"
  note "   or on github.com: Settings -> Secrets and variables -> Actions -> Variables."
  note "b. Once .github/workflows/deploy.yml is on main and one deploy has run green, step 7 (in the"
  note "   console; this prints the steps and checks the result):  bash $0 switch-trigger"
}

# ---------- step 7: who starts the main build ----------

# The branch pattern is changed by hand, in the console. gcloud could not do it for this trigger on
# 2026-12-11: `gcloud builds triggers update github --branch-pattern` answered INVALID_ARGUMENT, and
# `export` / `import` exist only in the beta track and were not tried further. One field in a form is
# not worth a third guess, so this function only says what to set and reports whether it is set.
set_pattern() {
  discover
  local now
  now=$(trigger_pattern)
  [ -n "$now" ] || die "cannot read the trigger $MAIN_TRIGGER in $REGION"
  if [ "$now" = "$1" ]; then
    note "$MAIN_TRIGGER has the branch pattern $1: done"
    return
  fi
  note "$MAIN_TRIGGER has the branch pattern $now. To change it:"
  note "  1. open https://console.cloud.google.com/cloud-build/triggers;region=$REGION?project=$PROJECT"
  note "  2. $MAIN_TRIGGER -> Edit -> Branch: $1 -> Save"
  note "  3. run this command again to check"
  return 1
}

cmd_switch_trigger() {
  say "step 7: only the GitHub Actions deploy starts $MAIN_TRIGGER"
  set_pattern "$MANUAL_PATTERN" || exit 1
  note "A push to main no longer starts the build by itself: the deploy workflow starts it after the"
  note "tests have passed. Undo: bash $0 unswitch-trigger"
}

cmd_unswitch_trigger() {
  say "undo of step 7: a push to main starts $MAIN_TRIGGER again"
  set_pattern "$AUTO_PATTERN" || exit 1
  note "With deploy.yml in place a merge is now built twice (harmless, slower). Only for going back."
}

case "${1:-}" in
  preflight) cmd_preflight ;;
  apply) cmd_apply ;;
  switch-trigger) cmd_switch_trigger ;;
  unswitch-trigger) cmd_unswitch_trigger ;;
  *)
    sed -n '2,12p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
    ;;
esac
