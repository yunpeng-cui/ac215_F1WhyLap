# Kubernetes deployment

The app runs on a Kubernetes cluster (GKE). Kubernetes keeps several copies of the app running: if
one fails, the others keep answering while a replacement starts, and the number of copies can be
changed with one command.

The same image runs on Cloud Run. The two platforms are switched on and off separately
([deployment.md](deployment.md)): the cluster costs money while it exists, so it is started by a
person and stays up until a person deletes it. While it is up it behaves like the Cloud Run site:
every merge to `main` is deployed to it, and it shows live races.

**Address:** https://whylap.endpoints.ac215-f1whylap.cloud.goog (the same after every start; it
answers only while a cluster is up).

## One command

```bash
make k8s-up           # everything, from nothing to the HTTPS address (about 12 minutes from nothing)
make k8s-down         # delete everything again
make k8s-preview      # show what k8s-up would create, change or delete, without doing it
make deploy-status    # is the cluster up, which image does it serve
```

`make k8s-up` is `pulumi up` on one program, [deploy/pulumi/\_\_main\_\_.py](../../deploy/pulumi/__main__.py),
followed by one step that points the fixed name at the new load balancer. Pulumi creates, in this order:

1. **The cluster** on Google Cloud: GKE, 2 machines.
2. **The namespace** `whylap`, from `k8s/namespace.yaml`.
3. **The Secret** with the demo password and API keys, copied from the Cloud Run service.
4. **The app**: ServiceAccount, Deployment, Service and PodDisruptionBudget, from `k8s/*.yaml`, with the release image.
5. **The public entry**: Gateway (HTTPS), two routes and two policies, from `k8s/gateway.yaml`.

It waits until every pod is ready. The Makefile then waits for the load balancer, points the name
at it, prints the address and the certificate's state, and points `kubectl` at the cluster.

**Which version is deployed.** The latest release: the image Cloud Build built from the last merge
to `main` and tagged `demo:release` in Artifact Registry. Nothing is built by `make k8s-up`. It no
longer asks Cloud Run which image it serves, so the cluster gets the newest build even while Cloud
Run is off. To deploy another image: `make k8s-up K8S_IMAGE=us-east1-docker.pkg.dev/ac215-f1whylap/whylap/demo:<tag>`.

**Safe to run again.** Pulumi records what it created (the `dev` stack, stored in the bucket
`gs://ac215-f1whylap-pulumi-state`) and changes only what differs. `make k8s-down` deletes exactly
what was created, the load balancer first and the cluster last.

Needed on the laptop: `gcloud`, `kubectl`, `pulumi`, `uv`, `python3`, the `gke-gcloud-auth-plugin`
(`gcloud components install gke-gcloud-auth-plugin`), and both Google logins
(`gcloud auth login` and `gcloud auth application-default login`). In a new Google Cloud project,
run `make k8s-init` once: it creates the state bucket, the fixed name and its certificate.

## What is deployed

```
browser -> https://whylap.endpoints.ac215-f1whylap.cloud.goog
        -> Gateway whylap                a Google load balancer: HTTPS on 443, port 80 only redirects
        -> HTTPRoute whylap-app          everything goes to the Service
        -> Service whylap-app            one address in front of all the pods, inside the cluster
        -> Deployment whylap-app         2 pods by default, one per node
             pod = one container, image whylap/demo:<tag>, API + React frontend on port 8080
```

| Item | Value |
|---|---|
| Cluster | `whylap-k8s`, GKE Standard, zone `us-east1-b`, 2 nodes of type `e2-medium`, 20 GB standard disks |
| Namespace | `whylap` |
| Image | the release (`demo:release`), built from the root `Dockerfile` |
| Copies | 2 by default (`replicas: 2`) |
| Per pod | requests 100m CPU and 384Mi memory, memory limit 1Gi |
| Health route | `GET /healthz`: 200 once the prediction files are loaded; needs no password |
| Secrets | Kubernetes Secret `whylap-secrets`: demo login, DeepSeek key, OpenF1 login |
| Entry | Gateway `whylap` (class `gke-l7-global-external-managed`), certificate map `whylap-certmap` |

## Files

| File | What it is |
|---|---|
| `deploy/pulumi/__main__.py` | the deployment as code: cluster, namespace, Secret, app, public entry |
| `deploy/pulumi/Pulumi.dev.yaml` | the cluster's settings: zone, number and type of machines, disk, Spot on or off |
| `k8s/namespace.yaml` | the `whylap` namespace |
| `k8s/deployment.yaml` | the pods: replicas, probes, resources, rolling update |
| `k8s/service.yaml` | one stable address inside the cluster |
| `k8s/gateway.yaml` | the public entry: HTTPS, redirect from HTTP, health check, timeout |
| `k8s/pdb.yaml` | keeps at least one pod up during planned node work |
| `deploy/platforms.sh` | the fixed name and its certificate; which platform is on |
| `deploy/endpoints/openapi.yaml` | the DNS record of the fixed name, as a template |
| `cloudbuild.k8s.yaml` | the same Makefile targets, run by Cloud Build |

The app's objects stay plain Kubernetes YAML, so they read like any Kubernetes example; Pulumi
loads them and fills in only the image. To change the cluster, edit `Pulumi.dev.yaml` (for example
`nodeCount`); to change the app, edit a file in `k8s/`. Then `make k8s-preview` and `make k8s-up`.

## Deployed on every merge

A merge to `main` reaches the cluster without anyone running a command, as long as a cluster is up:

```
merge -> GitHub Actions `tests` pass -> GitHub Actions `deploy` (.github/workflows/deploy.yml)
      -> Cloud Build builds demo:<commit>, tags it demo:release
      -> Cloud Build whylap-k8s, _ACTION=deploy -> make k8s-deploy
           cluster running?  yes: make k8s-up K8S_IMAGE=demo:<commit>   (Pulumi replaces the pods one at a time)
                             no:  "the cluster is down, nothing was deployed there"
      -> the Actions run checks: kubectl rollout status, the pods, the image they run
```

* `k8s-deploy` never creates a cluster. Down stays down and costs nothing; the next `make k8s-up`
  starts on the newest release, so nothing is missed.
* Because the deploy is `pulumi up`, a change to a file in `k8s/` or to `Pulumi.dev.yaml` merged
  to `main` is applied as well, not only a new image.
* The run page shows one row per platform: deployed, or skipped because it is off.
* One-time setup: [deploy/K8S_CD_SETUP.md](../../deploy/K8S_CD_SETUP.md).

## The address: fixed, and HTTPS

Until MS5 the Service itself was public: plain HTTP on an IP address that changed with every new
cluster. Three pieces replace that:

| Piece | What it does | Lives |
|---|---|---|
| The name `whylap.endpoints.ac215-f1whylap.cloud.goog` | `.cloud.goog` is a domain Google runs and shares with every project, free. Deploying `deploy/endpoints/openapi.yaml` publishes the DNS record | outside the cluster (Cloud Endpoints) |
| The certificate `whylap-cert` | Google managed: issued and renewed by Google, no file to keep | outside the cluster (Certificate Manager) |
| The Gateway | GKE turns it into a Google HTTPS load balancer and attaches the certificate | in the cluster, `k8s/gateway.yaml` |

The name and the certificate are created once (`make k8s-init`) and survive `make k8s-down`. The
load balancer's address is still new with every new cluster, so:

* `make k8s-up` ends by pointing the name at the new address (a few minutes for DNS to follow);
* `make k8s-down` starts by parking the name on `192.0.2.1`, an address nobody can own. Left on the
  old address, the name would lead to whoever Google gives that address to next.

No address is reserved. A reserved address would be fixed too, but Google bills one that is not
in use (about $7 a month), and the rule here is that a cluster that is down costs nothing.

**The certificate needs the cluster to be issued.** Google proves the name is ours by reaching the
load balancer that serves it; for a name on Google's own domain there is no other way. So:

* the first `make k8s-up` ever: HTTPS starts working when the certificate turns `ACTIVE`, which can
  take up to an hour. `make k8s-cert-status` shows the state;
* later starts: the certificate is already there, HTTPS works as soon as the load balancer and DNS are ready;
* after a long pause: a certificate lasts about 90 days and is renewed only while the cluster is
  up. If it expired, the first start waits again. If it stays failed, `make k8s-cert-reset` asks
  for a new one.

A purchased domain would remove both waits (its certificate can be issued and renewed without the
cluster) for about $10 a year; not needed for this project.

## Scaling by hand

```bash
kubectl scale deployment whylap-app -n whylap --replicas=3    # more copies
kubectl scale deployment whylap-app -n whylap --replicas=2    # fewer copies
kubectl get deployment,pods -n whylap -o wide                 # what runs, and on which node
```

or `make k8s-scale REPLICAS=3` and `make k8s-status`. A manual scale is temporary: the lasting
number of copies is `replicas` in `k8s/deployment.yaml`, and the next deploy sets it back.

Recorded on 2026-11-21, on the three-node cluster of MS4 ([02_scale_up_down.log](../evidence/ms4-k8s/02_scale_up_down.log)):

| Step | Command | Result |
|---|---|---|
| Before | `kubectl get deployment` | `2/2` ready, on 2 nodes |
| Up | `kubectl scale ... --replicas=5` | `5/5` ready about 8 seconds later, on all 3 nodes |
| Down | `kubectl scale ... --replicas=2` | `2/2`; three pods removed, the two left are on different nodes |

With two nodes there is room for three copies, so the MS5 recording scales 2 to 3 and back:
[evidence/ms5-k8s](../evidence/ms5-k8s/README.md). Measured on 2026-12-11 with two copies running:
the nodes had 39m and 241m of CPU left to promise (GKE's own pods, including those of the Gateway
and of logging and monitoring, take most of an `e2-medium`), and one copy asks for 150m. A fourth
copy stayed `Pending` with "Insufficient cpu". For more copies set `nodeCount: "3"` in
`Pulumi.dev.yaml` and run `make k8s-up`, or lower the CPU requests in `k8s/deployment.yaml`.

## If one copy fails

Two tests, both with the site being called every half second from outside (MS4, 2026-11-21):

| Test | What was done | What happened | Log |
|---|---|---|---|
| Pod deleted | `kubectl delete pod <name>` | a replacement was created at once and was ready within 25 s; 50 of 50 calls answered 200 | [03_self_healing.log](../evidence/ms4-k8s/03_self_healing.log) |
| Container stopped | the server process inside one pod was stopped | Kubernetes restarted the container (`RESTARTS 1`); 59 of 60 calls answered 200, one failed at the moment the process stopped | [04_container_restart.log](../evidence/ms4-k8s/04_container_restart.log) |

The one failed call is expected: a request already sent to the stopping pod is lost. The
readiness probe then takes that pod out of the Service until it answers again.

## Why the pieces are set the way they are

* **Probes.** `startupProbe` gives a new pod up to 60 s to load its files. `readinessProbe`
  decides whether the pod receives traffic. `livenessProbe` restarts a container that stops
  answering. All three call `/healthz`, because the rest of the site is behind the demo password
  and a probe cannot send one.
* **The load balancer has its own health check.** It asks each pod itself before sending traffic,
  and by default it asks for `/`, which this app answers with 401. Every pod would look broken and
  the site would answer 502. `HealthCheckPolicy` in `k8s/gateway.yaml` makes it ask `/healthz`.
* **Timeout 300 s.** The load balancer gives up on a request after 30 s by default. A Race Agent
  question can take longer; `GCPBackendPolicy` raises the limit to the 300 s Cloud Run allows.
* **HTTP only redirects.** Port 80 answers "use https". The demo password never travels unencrypted.
* **Rolling update, `maxUnavailable: 0`.** A new image replaces pods one at a time, and an old pod
  is removed only after its replacement is ready.
* **Spread over nodes.** `topologySpreadConstraints` prefers different nodes for the copies, so
  losing one node does not lose every copy.
* **Two nodes, not three.** Three were for the MS4 demonstration (five copies on three machines).
  Two run the default two copies on separate machines for a third less, with room for one more.
* **CPU request 100m.** With 250m the fifth pod stayed `Pending` ("Insufficient cpu"): an
  `e2-medium` node offers 940m and GKE's own pods already use 300 to 750m. An idle pod was
  measured at about 5m CPU and 260Mi with `kubectl top pods`. Each pod also carries the small
  helper that mounts the live folder (50m).
* **Secret before app.** A pod reads its environment only when it starts, so Pulumi creates the
  Secret first. A fingerprint of the secret values is put on the pods, so they are replaced when
  a secret changes and left alone when it does not.
* **Entry after app, deleted before it.** Deleting the Gateway is what removes the Google load
  balancer. Pulumi deletes in reverse order, so the Gateway goes first and the cluster last; a
  cluster deleted with its Gateway still in place can leave a load balancer behind, still billed.
* **`/healthz` works in the cluster, not on Cloud Run.** Cloud Run reserves that path and answers
  it with its own 404 page, so the route cannot be tested on the Cloud Run site. An image built
  before 2026-11-21 has no such route; its pods never become ready and `make k8s-up` fails after
  Pulumi's wait times out.

## Live races

The pods mount `gs://ac215-f1whylap-data/live/` read only (k8s/deployment.yaml), the folder the
live runner writes and the Cloud Run site reads. One run feeds every platform that is on, so a
cluster that is up shows the same live race as Cloud Run, with nothing extra to start.

The race-day automation ([LIVE_AUTOMATION.md](LIVE_AUTOMATION.md)) starts that run by itself for
every Grand Prix. Since MS5 it does not touch the cluster: it does not create one before a race and
does not delete one after it. A cluster that is down on race day stays down (the race is on the
Cloud Run site); one a person started stays up through the race and after it.

Between races, a rehearsal shows the same path: start the runner on a finished race
(`--replay`, [LIVE_CLOUD.md](../../deploy/LIVE_CLOUD.md)) and compare `/api/live/status` on both sites.

## Limits

* **The first HTTPS start waits for the certificate** (up to an hour), and so does the first start
  after the certificate has expired. See "The address".
* **The secrets come from the Cloud Run service.** `make k8s-up` copies them from its definition,
  so the service must exist even when Cloud Run is off (`make cloudrun-off` keeps it). Moving the
  five values to Secret Manager would remove that dependency.
* **The live folder needs a one-time grant.** The pods read the bucket as the Kubernetes account
  `whylap-app`; the permission is granted once by hand
  ([LIVE_AUTOMATION_SETUP.md](../../deploy/LIVE_AUTOMATION_SETUP.md), step 7). Without it the app's
  pods wait for their volume and `make k8s-up` times out.
* **A brand-new cluster may not know the Gateway types yet.** GKE installs them while the cluster
  starts. If `make k8s-up` stops with `no matches for kind "Gateway"`, run it again.
* **`/api/metrics` is per pod.** Each pod counts only its own requests. Cloud Logging has all of them.
* **Scaling is manual.** There is no autoscaler (HPA) and the node count is fixed.
* **Secrets are in the Pulumi state.** The copied values are stored in the private state bucket,
  marked secret but encrypted with an empty passphrase. Anyone who can read that bucket can
  already read the same values on the Cloud Run service.
* **Nothing deletes a forgotten cluster.** The race-day automation used to; now only a person
  does. `make deploy-status` shows whether one is up.

## Cost and clean-up

While the cluster exists, per day at list prices in `us-east1` (checked 2026-12-11):

| Item | Per day |
|---|---|
| 2 `e2-medium` nodes at $0.0335 an hour | $1.61 |
| their two public addresses at $0.005 an hour | $0.24 |
| two 20 GB standard disks | $0.05 |
| the load balancer (forwarding rules, $0.025 an hour) | $0.60 |
| **Total** | **about $2.50** (about $0.10 an hour) |

* Until MS5: three nodes with 30 GB balanced disks, about $3.70 a day.
* GKE's own fee of $0.10 an hour per cluster is covered by its free tier (one zonal cluster per
  billing account). With a second cluster on the same billing account it would add $2.40 a day.
* `spot: "true"` in `Pulumi.dev.yaml` halves the node price (about $1.60 a day in total). Google
  may take a Spot machine back at short notice; with two copies on two machines the site survives
  losing one. Off by default so a demonstration is not interrupted.
* `make k8s-down` deletes all of it, and the cluster then costs nothing. The name, the certificate,
  the state bucket and the images in Artifact Registry stay (the first two are free, the last two
  cost cents a month), so `make k8s-up` brings it all back.
