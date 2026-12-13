#!/usr/bin/env bash
# The two places the app runs (Cloud Run and GKE) and the fixed name of the GKE site.
# The Makefile calls this; each command is also safe to run by hand, and safe to run again.
#
#   bash deploy/platforms.sh status          which platform is on, what it serves, both addresses
#
#   bash deploy/platforms.sh cloudrun-off    close the Cloud Run site (settings and secrets stay)
#   bash deploy/platforms.sh cloudrun-on     open it again, on the newest release
#   bash deploy/platforms.sh cloudrun-state  prints on | off | missing        (used by the deploy)
#   bash deploy/platforms.sh k8s-state       prints on | off                  (used by the deploy)
#
#   bash deploy/platforms.sh edge-init       once per project: the name and its certificate
#   bash deploy/platforms.sh dns-point       after `pulumi up`: wait for the Gateway, point the name at it
#   bash deploy/platforms.sh dns-park        before `pulumi destroy`: point the name away from the cluster
#   bash deploy/platforms.sh cert-status     the certificate's state and expiry
#   bash deploy/platforms.sh cert-reset      delete the certificate and ask for a new one
#
# "On" means: Cloud Run accepts requests from the internet (ingress "all"); GKE has a running
# cluster. A merge to main is deployed to every platform that is on (.github/workflows/deploy.yml).
#
# Why "off" for Cloud Run is a closed door and not a deleted service: an idle Cloud Run service
# already costs nothing (it scales to zero), and the service definition is where the demo password
# and API keys are kept. The GKE deployment copies them from there (deploy/pulumi/__main__.py).

set -euo pipefail
cd "$(dirname "$0")/.."

PROJECT=${WHYLAP_PROJECT:-ac215-f1whylap}
REGION=${WHYLAP_REGION:-us-east1}
CLUSTER=${WHYLAP_CLUSTER:-whylap-k8s}
RUN_SERVICE=${WHYLAP_RUN_SERVICE:-whylap-demo}
IMAGE_REPO=${WHYLAP_IMAGE_REPO:-$REGION-docker.pkg.dev/$PROJECT/whylap/demo}
RELEASE_TAG=${WHYLAP_RELEASE_TAG:-release}
HOST=${K8S_HOST:-whylap.endpoints.$PROJECT.cloud.goog}

NAMESPACE=whylap
GATEWAY=whylap
DEPLOYMENT=whylap-app
# The certificate lives in Certificate Manager, outside the cluster, so it survives `make k8s-down`.
# k8s/gateway.yaml names the map in its `networking.gke.io/certmap` annotation.
CERT=whylap-cert
CERT_MAP=whylap-certmap
CERT_ENTRY=whylap-cert-entry
# Where the name points while there is no cluster. 192.0.2.1 is from a range reserved for
# documentation (RFC 5737): nobody can ever own it. Leaving the name on the old address instead
# would be a risk, because Google hands a released address to whoever asks next.
PARKED_IP=192.0.2.1

export CLOUDSDK_CORE_DISABLE_PROMPTS=1 # never stop to ask a question nobody can see

say() { printf '\n== %s\n' "$*"; }
note() { printf '   %s\n' "$*"; }
die() { printf '\nSTOPPED: %s\n' "$*" >&2; exit 1; }
g() { gcloud --project "$PROJECT" "$@"; }
exists() { "$@" >/dev/null 2>&1; }

# ---------- which platform is on ----------

cluster_status() { # RUNNING, PROVISIONING, ... or nothing when there is no cluster
  g container clusters list --filter="name=$CLUSTER" --format='value(status)'
}

state_of() { # on | off, from a cluster status
  case "$1" in
    # RECONCILING is a running cluster being upgraded by Google; it still serves and can be deployed to
    RUNNING | RECONCILING) echo on ;;
    *) echo off ;;
  esac
}

k8s_state() {
  local status
  status=$(cluster_status) || die "could not list GKE clusters (is gcloud logged in?)"
  state_of "$status"
}

# The Cloud Run service as JSON, or nothing when it does not exist. Any other failure stops.
run_service_json() {
  local out err
  err=$(mktemp)
  if out=$(g run services describe "$RUN_SERVICE" --region "$REGION" --format=json 2>"$err"); then
    printf '%s' "$out"
  elif grep -qiE 'cannot find service|NOT_FOUND' "$err"; then # gcloud's words for "no such service"
    :
  else
    cat "$err" >&2
    die "could not read the Cloud Run service $RUN_SERVICE"
  fi
}

# Read with grep and sed, not a JSON tool: this also runs inside Cloud Build's gcloud image, which
# has neither python3 nor jq on its PATH (the first deploy stopped on exactly that).
#
# The door: annotation run.googleapis.com/ingress = all | internal | internal-and-cloud-load-balancing.
# The closing quote in the pattern keeps "run.googleapis.com/ingress-status" from matching.
cloudrun_state() { # on | off | missing
  local json ingress
  json=$(run_service_json) || exit 1
  if [ -z "$json" ]; then
    echo missing
    return
  fi
  # `|| true`: a service that never had the annotation set is open to everyone, which is "on"
  ingress=$(printf '%s' "$json" | grep -o '"run.googleapis.com/ingress": *"[^"]*"' | head -1 | sed 's/.*: *"\(.*\)"/\1/' || true)
  if [ "$ingress" = internal ]; then echo off; else echo on; fi
}

run_field() { # run_field <gcloud format key>: one value of the service, or nothing
  g run services describe "$RUN_SERVICE" --region "$REGION" --format="value($1)" 2>/dev/null || true
}

release_ref() { # the release image by digest, or nothing when no build has set the tag yet
  local digest
  digest=$(g artifacts docker images describe "$IMAGE_REPO:$RELEASE_TAG" \
    --format='value(image_summary.digest)' 2>/dev/null || true)
  if [ -n "$digest" ]; then echo "$IMAGE_REPO@$digest"; fi
}

cmd_cloudrun_off() {
  [ "$(cloudrun_state)" != missing ] || die "there is no Cloud Run service $RUN_SERVICE"
  say "closing the Cloud Run site"
  g run services update "$RUN_SERVICE" --region "$REGION" --ingress internal
  note "off: the address now answers 404 and no instance starts, so it costs nothing."
  note "Its settings, secrets and live volume are kept. Merges to main skip it until: make cloudrun-on"
}

cmd_cloudrun_on() {
  [ "$(cloudrun_state)" != missing ] || die "there is no Cloud Run service $RUN_SERVICE (docs/guides/deployment.md, one-time deployment)"
  local image
  image=$(release_ref)
  say "opening the Cloud Run site"
  if [ -n "$image" ]; then
    # While it was off, merges were not deployed here: bring it to the newest release in the same step
    g run services update "$RUN_SERVICE" --region "$REGION" --ingress all --image "$image"
    note "on, serving the release $image"
  else
    g run services update "$RUN_SERVICE" --region "$REGION" --ingress all
    note "on, with the image it already had (no image is tagged '$RELEASE_TAG' yet)"
  fi
}

cmd_status() {
  local state image url status release
  state=$(cloudrun_state)
  image=$(run_field 'spec.template.spec.containers[0].image')
  url=$(run_field 'status.url')
  say "Cloud Run ($RUN_SERVICE): ${state}"
  [ -z "$image" ] || note "image:   $image"
  [ -z "$url" ] || note "address: $url"
  [ "$state" != off ] || note "closed with make cloudrun-off; open it with make cloudrun-on"

  status=$(cluster_status) || die "could not list GKE clusters (is gcloud logged in?)"
  if [ -n "$status" ]; then
    say "GKE ($CLUSTER): $(state_of "$status") ($status)"
  else
    say "GKE ($CLUSTER): off (no cluster)"
  fi
  note "address: https://$HOST  (answers only while the cluster is up)"
  if [ -n "$status" ]; then
    note "costs money for as long as it exists; delete it with make k8s-down"
    # Only if kubectl already points at this cluster: `status` changes nothing, not even ~/.kube/config
    if command -v kubectl >/dev/null && kubectl config current-context 2>/dev/null | grep -q "$CLUSTER"; then
      note "image:   $(kubectl get deployment "$DEPLOYMENT" -n "$NAMESPACE" \
        -o jsonpath='{.spec.template.spec.containers[0].image}' 2>/dev/null || echo '?')"
      note "copies:  $(kubectl get deployment "$DEPLOYMENT" -n "$NAMESPACE" \
        -o jsonpath='{.status.readyReplicas}/{.spec.replicas} ready' 2>/dev/null || echo '?')"
    fi
  fi

  release=$(release_ref)
  say "newest release (what a merge to main built last)"
  note "${release:-no image is tagged '$RELEASE_TAG' yet (the first deploy after this change sets it)}"
}

# ---------- the fixed name and its certificate ----------

resolved() { # the address the name resolves to right now, or nothing
  # Whichever lookup tool the machine has: a Mac has python3 and dig, Cloud Build's image has getent
  if command -v getent >/dev/null; then
    getent ahostsv4 "$HOST" 2>/dev/null | awk 'NR==1 {print $1}' || true
  elif command -v python3 >/dev/null; then
    python3 -c 'import socket, sys; print(socket.gethostbyname(sys.argv[1]))' "$HOST" 2>/dev/null || true
  elif command -v dig >/dev/null; then
    dig +short A "$HOST" 2>/dev/null | grep -E '^[0-9.]+$' | head -1 || true
  fi
}

dns_deploy() { # dns_deploy <ip>: publish  name -> ip
  local dir
  dir=$(mktemp -d)
  sed -e "s/__HOST__/$HOST/g" -e "s/__TARGET__/$1/g" deploy/endpoints/openapi.yaml >"$dir/openapi.yaml"
  g endpoints services deploy "$dir/openapi.yaml" >/dev/null
  note "$HOST -> $1"
}

cert_state() {
  g certificate-manager certificates describe "$CERT" --format='value(managed.state)' 2>/dev/null || true
}

cmd_edge_init() {
  say "APIs for the name and the certificate (turning one on costs nothing)"
  g services enable servicemanagement.googleapis.com servicecontrol.googleapis.com \
    endpoints.googleapis.com certificatemanager.googleapis.com

  say "the name $HOST"
  if exists g endpoints services describe "$HOST"; then
    note "exists; now resolves to: $(resolved || true)"
  else
    dns_deploy "$PARKED_IP"
    note "created and parked; make k8s-up points it at the cluster"
  fi

  say "the certificate (Google issues and renews it; free)"
  if exists g certificate-manager certificates describe "$CERT"; then
    note "certificate $CERT exists: $(cert_state)"
  else
    # No --dns-authorizations: Google proves we hold the name by reaching the load balancer that
    # serves it, which is the only way for a name on Google's own cloud.goog domain.
    g certificate-manager certificates create "$CERT" --domains="$HOST"
  fi
  exists g certificate-manager maps describe "$CERT_MAP" ||
    g certificate-manager maps create "$CERT_MAP"
  exists g certificate-manager maps entries describe "$CERT_ENTRY" --map="$CERT_MAP" ||
    g certificate-manager maps entries create "$CERT_ENTRY" --map="$CERT_MAP" \
      --certificates="$CERT" --hostname="$HOST"
  note "map $CERT_MAP -> $CERT for $HOST"
  note "The certificate is issued the first time the cluster is up and the name points at it"
  note "(make k8s-up); that first time can take up to an hour. Watch it: make k8s-cert-status"
}

cmd_dns_point() {
  command -v kubectl >/dev/null || die "kubectl is needed to read the Gateway's address"
  say "waiting for the load balancer of Gateway $GATEWAY (usually 3 to 6 minutes on a new cluster)"
  local ip="" tries=0
  until [ -n "$ip" ]; do
    ip=$(kubectl get gateway "$GATEWAY" -n "$NAMESPACE" -o jsonpath='{.status.addresses[0].value}' 2>/dev/null || true)
    [ -n "$ip" ] && break
    tries=$((tries + 1))
    [ "$tries" -le 90 ] || die "the Gateway has no address after 15 minutes: kubectl describe gateway $GATEWAY -n $NAMESPACE"
    sleep 10
  done
  note "load balancer address: $ip"

  say "the name"
  if [ "$(resolved)" = "$ip" ]; then
    note "$HOST already points at $ip"
  else
    dns_deploy "$ip"
    tries=0
    until [ "$(resolved)" = "$ip" ]; do
      tries=$((tries + 1))
      if [ "$tries" -gt 30 ]; then
        note "not visible from this machine after 5 minutes; DNS can take a little longer"
        break
      fi
      sleep 10
    done
  fi

  say "the site"
  local state code=""
  state=$(cert_state)
  tries=0
  while [ "$tries" -lt 30 ]; do
    code=$(curl -s -o /dev/null -m 10 -w '%{http_code}' "https://$HOST/healthz" 2>/dev/null || true)
    [ "$code" = 200 ] && break
    # No point in waiting five minutes for HTTPS while the certificate is still being issued
    [ "$state" = ACTIVE ] || [ "$tries" -lt 6 ] || break
    tries=$((tries + 1))
    sleep 10
  done
  if [ "$code" = 200 ]; then
    note "https://$HOST answers (GET /healthz -> 200)"
  else
    note "https://$HOST does not answer yet (GET /healthz -> ${code:-no connection})."
    note "certificate: ${state:-not found (run make k8s-init)}"
    if [ "$state" != ACTIVE ]; then
      note "Google is still issuing the certificate. The first time, and after it has expired"
      note "(about 90 days without the cluster being up), that takes up to an hour. Nothing to do"
      note "but wait: make k8s-cert-status. The pods are checked separately: make k8s-status"
    else
      note "The load balancer may still be checking the pods; try again in a few minutes."
    fi
  fi
}

cmd_dns_park() {
  if ! exists g endpoints services describe "$HOST"; then
    note "the name $HOST does not exist yet (make k8s-init); nothing to park"
  elif [ "$(resolved)" = "$PARKED_IP" ]; then
    note "$HOST is already parked"
  else
    say "pointing the name away from the cluster"
    dns_deploy "$PARKED_IP"
  fi
}

cmd_cert_status() {
  g certificate-manager certificates describe "$CERT" \
    --format='yaml(name,managed.state,managed.provisioningIssue,managed.authorizationAttemptInfo,expireTime)'
  note "$HOST resolves to: $(resolved)"
  note "ACTIVE = in use. PROVISIONING = being issued: needs the cluster up and the name pointing at it."
}

cmd_cert_reset() {
  say "deleting certificate $CERT and asking for a new one (the map $CERT_MAP stays, so the Gateway needs no change)"
  ! exists g certificate-manager maps entries describe "$CERT_ENTRY" --map="$CERT_MAP" ||
    g certificate-manager maps entries delete "$CERT_ENTRY" --map="$CERT_MAP"
  ! exists g certificate-manager certificates describe "$CERT" ||
    g certificate-manager certificates delete "$CERT"
  g certificate-manager certificates create "$CERT" --domains="$HOST"
  g certificate-manager maps entries create "$CERT_ENTRY" --map="$CERT_MAP" \
    --certificates="$CERT" --hostname="$HOST"
  note "issued once the cluster is up and the name points at it (up to an hour): make k8s-cert-status"
}

case "${1:-}" in
  status) cmd_status ;;
  cloudrun-off) cmd_cloudrun_off ;;
  cloudrun-on) cmd_cloudrun_on ;;
  cloudrun-state) cloudrun_state ;;
  k8s-state) k8s_state ;;
  release-ref) release_ref ;;
  edge-init) cmd_edge_init ;;
  dns-point) cmd_dns_point ;;
  dns-park) cmd_dns_park ;;
  cert-status) cmd_cert_status ;;
  cert-reset) cmd_cert_reset ;;
  *)
    sed -n '2,17p' "$0" | sed 's/^# \{0,1\}//'
    exit 2
    ;;
esac
