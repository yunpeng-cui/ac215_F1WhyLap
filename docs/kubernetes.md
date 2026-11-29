# Kubernetes deployment

The app also runs on a Kubernetes cluster (GKE). Kubernetes keeps several copies of the app
running: if one fails, the others keep answering while a replacement starts, and the number of
copies can be changed with one command.

Cloud Run stays the main deployment (`cloudbuild.yaml`) and the permanent address. This is the
same image on a second platform, added for Milestone 4, started and removed on demand.

## One command

```bash
make k8s-up           # everything, from nothing to a public address (about 10 minutes the first time)
make k8s-down         # delete everything again
make k8s-preview      # show what k8s-up would create, change or delete, without doing it
```

All three call one Pulumi program, [deploy/pulumi/\_\_main\_\_.py](../deploy/pulumi/__main__.py).
There are no deployment scripts. `make k8s-up` is `pulumi up`, and it creates, in this order:

1. **The cluster** on Google Cloud: GKE, 3 machines.
2. **The namespace** `whylap`, from `k8s/namespace.yaml`.
3. **The Secret** with the demo password and API keys, copied from the Cloud Run service.
4. **The app**: Deployment, Service and PodDisruptionBudget, from `k8s/*.yaml`, with the release image.

It then waits until every pod is ready and the load balancer has a public IP, prints the address
and points `kubectl` at the cluster.

**Which version is deployed.** The latest release: the image the Cloud Run service is serving
now, which Cloud Build built from the last merge to `main`. Nothing is built by `make k8s-up`.
To deploy another image: `make k8s-up K8S_IMAGE=us-east1-docker.pkg.dev/ac215-f1whylap/whylap/demo:<tag>`.

**Safe to run again.** Pulumi records what it created (the `dev` stack, stored in the bucket
`gs://ac215-f1whylap-pulumi-state`) and changes only what differs. After a new release,
`make k8s-up` rolls the new image out pod by pod. `make k8s-down` deletes exactly what was created,
including the load balancer.

Needed on the laptop: `gcloud`, `kubectl`, `pulumi`, `uv`, the `gke-gcloud-auth-plugin`
(`gcloud components install gke-gcloud-auth-plugin`), and both Google logins
(`gcloud auth login` and `gcloud auth application-default login`). In a new Google Cloud project,
run `make k8s-init` once to create the state bucket.

## What is deployed

```
browser -> Load balancer (public IP, port 80)
        -> Service whylap-app            one address in front of all the pods
        -> Deployment whylap-app         2 pods by default, spread over 3 nodes
             pod = one container, image whylap/demo:<tag>, API + React frontend on port 8080
```

| Item | Value |
|---|---|
| Cluster | `whylap-k8s`, GKE Standard, zone `us-east1-b`, 3 nodes of type `e2-medium` |
| Namespace | `whylap` |
| Image | the release on Cloud Run, built from the root `Dockerfile` |
| Copies | 2 by default (`replicas: 2`) |
| Per pod | requests 100m CPU and 384Mi memory, memory limit 1Gi |
| Health route | `GET /healthz`: 200 once the prediction files are loaded; needs no password |
| Secrets | Kubernetes Secret `whylap-secrets`: demo login, DeepSeek key, OpenF1 login |

## Files

| File | What it is |
|---|---|
| `deploy/pulumi/__main__.py` | the whole deployment as code: cluster, namespace, Secret, app |
| `deploy/pulumi/Pulumi.dev.yaml` | the cluster's settings: zone, number and type of machines |
| `k8s/namespace.yaml` | the `whylap` namespace |
| `k8s/deployment.yaml` | the pods: replicas, probes, resources, rolling update |
| `k8s/service.yaml` | one stable address with a public load balancer |
| `k8s/pdb.yaml` | keeps at least one pod up during planned node work |

The app's objects stay plain Kubernetes YAML, so they read like any Kubernetes example; Pulumi
loads them and fills in only the image. To change the cluster, edit `Pulumi.dev.yaml` (for
example `nodeCount`); to change the app, edit a file in `k8s/`. Then `make k8s-preview` and `make k8s-up`.

## Scaling by hand

```bash
kubectl scale deployment whylap-app -n whylap --replicas=5    # more copies
kubectl scale deployment whylap-app -n whylap --replicas=2    # fewer copies
kubectl get deployment,pods -n whylap -o wide                 # what runs, and on which node
```

or `make k8s-scale REPLICAS=5` and `make k8s-status`. A manual scale is temporary; the lasting
number of copies is `replicas` in `k8s/deployment.yaml`.

Recorded on 2026-11-21 ([02_scale_up_down.log](evidence/ms4-k8s/02_scale_up_down.log)):

| Step | Command | Result |
|---|---|---|
| Before | `kubectl get deployment` | `2/2` ready, on 2 nodes |
| Up | `kubectl scale ... --replicas=5` | `5/5` ready about 8 seconds later, on all 3 nodes |
| Down | `kubectl scale ... --replicas=2` | `2/2`; three pods removed, the two left are on different nodes |

## If one copy fails

Two tests, both with the site being called every half second from outside:

| Test | What was done | What happened | Log |
|---|---|---|---|
| Pod deleted | `kubectl delete pod <name>` | a replacement was created at once and was ready within 25 s; 50 of 50 calls answered 200 | [03_self_healing.log](evidence/ms4-k8s/03_self_healing.log) |
| Container stopped | the server process inside one pod was stopped | Kubernetes restarted the container (`RESTARTS 1`); 59 of 60 calls answered 200, one failed at the moment the process stopped | [04_container_restart.log](evidence/ms4-k8s/04_container_restart.log) |

The one failed call is expected: a request already sent to the stopping pod is lost. The
readiness probe then takes that pod out of the Service until it answers again.

## Why the pieces are set the way they are

* **Probes.** `startupProbe` gives a new pod up to 60 s to load its files. `readinessProbe`
  decides whether the pod receives traffic. `livenessProbe` restarts a container that stops
  answering. All three call `/healthz`, because the rest of the site is behind the demo password
  and a probe cannot send one.
* **Rolling update, `maxUnavailable: 0`.** A new image replaces pods one at a time, and an old pod
  is removed only after its replacement is ready.
* **Spread over nodes.** `topologySpreadConstraints` prefers different nodes for the copies, so
  losing one node does not lose every copy.
* **CPU request 100m.** With 250m the fifth pod stayed `Pending` ("Insufficient cpu"): an
  `e2-medium` node offers 940m and GKE's own pods already use 300 to 750m. An idle pod was
  measured at about 5m CPU and 260Mi with `kubectl top pods`.
* **Secret before app.** A pod reads its environment only when it starts, so Pulumi creates the
  Secret first. A fingerprint of the secret values is put on the pods, so they are replaced when
  a secret changes and left alone when it does not.
* **`/healthz` works in the cluster, not on Cloud Run.** Cloud Run reserves that path and answers
  it with its own 404 page, so the route cannot be tested on the Cloud Run site. The Kubernetes
  probes call the pod directly, where it answers. An image built before 2026-11-21 has no such
  route; its pods never become ready and `make k8s-up` fails after Pulumi's wait times out.

## Limits

* **Plain HTTP.** The load balancer has no TLS certificate, so the demo password travels
  unencrypted. Acceptable for a short demo, not for production. Cloud Run serves HTTPS.
* **Live data is read-only and needs a one-time grant.** The pods mount `gs://ac215-f1whylap-data/live/`
  (k8s/deployment.yaml) as the Kubernetes account `whylap-app`; the bucket permission is granted
  once by hand ([LIVE_AUTOMATION_SETUP.md](../deploy/LIVE_AUTOMATION_SETUP.md), step 7). Without
  it the app's pods wait for their volume and `make k8s-up` times out.
* **`/api/metrics` is per pod.** Each pod counts only its own requests. Cloud Logging has all of them.
* **Scaling is manual.** There is no autoscaler (HPA) and node count is fixed at 3.
* **Secrets are in the Pulumi state.** The copied values are stored in the private state bucket,
  marked secret but encrypted with an empty passphrase. Anyone who can read that bucket can
  already read the same values on the Cloud Run service.
* **Not in CI.** A merge to `main` deploys Cloud Run only; the cluster is updated by running
  `make k8s-up`.

## On race days, automatically

The cluster is brought up 40 minutes before each Grand Prix (ready about 30 minutes before) and taken down after it, by the same
`make k8s-up` / `make k8s-down` run in Cloud Build (`cloudbuild.k8s.yaml`, trigger `whylap-k8s`).
The live runner starts the `down` build when it stops, and a timer at start + 5 hours runs it again
in case the runner did not. See [LIVE_AUTOMATION.md](LIVE_AUTOMATION.md). The pods read the live race
from the bucket's `live/` folder, so the Live page here shows the same race as the Cloud Run site.
The address changes each time the cluster is created; the `k8s-up` build log ends with it.

## Cost and clean-up

The cluster costs money for as long as it exists: three `e2-medium` nodes and one load balancer,
roughly 3 to 5 US dollars a day. `make k8s-down` deletes all of it. The state bucket, the images
in Artifact Registry and the files in the repository stay, so `make k8s-up` brings it all back.
