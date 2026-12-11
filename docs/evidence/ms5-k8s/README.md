# MS5 evidence: Kubernetes

What MS5 asks to be shown for Kubernetes, the command that shows it, and the file to save the
output in. **Nothing is recorded yet**: the files below are created by running the commands with a
cluster up. Each recording starts with the date and the commit, as the MS4 logs do
([../ms4-k8s](../ms4-k8s/)).

Before recording: the one-time setup ([deploy/K8S_CD_SETUP.md](../../../deploy/K8S_CD_SETUP.md)),
then `make k8s-up` and a certificate that is `ACTIVE` (`make k8s-cert-status`).

| MS5 item | What to record | Command | Save as |
|---|---|---|---|
| Deploy the application to a cluster | nodes, Deployment, pods, Gateway with its address, `/healthz` over HTTPS | `kubectl get nodes`, `make k8s-status`, `curl -s -o /dev/null -w '%{http_code}' https://whylap.endpoints.ac215-f1whylap.cloud.goog/healthz` | `01_deploy_https.log` |
| One command, from nothing | the whole `make k8s-up`, with its duration | `make k8s-up 2>&1 \| tee ...` | `02_one_command_up.log` |
| Scale up and down by hand, with the commands | 2 copies, then 4, then 2, with the time each took and the node of every pod | `make k8s-scale REPLICAS=4`, `make k8s-scale REPLICAS=2` | `03_scale_up_down.log`, plus a screenshot of GKE, Workloads, `whylap-app` at 4 and at 2 |
| Deploy to the cluster on a merge to main | the `deploy` run of a real merge: summary table, and the step "Check the rollout on the cluster" | Actions, `deploy`, the run; `gh run view <id> --log` | `04_cd_run.log`, plus a screenshot of the run summary |
| The same merge, both platforms | `make deploy-status` before and after the merge: both serve the new commit | `make deploy-status` | `05_both_platforms.log` |
| GKE only | `make cloudrun-off`, a merge, the run summary with Cloud Run skipped and GKE deployed, then `make cloudrun-on` | as written | `06_gke_only.log` |
| Cluster down | a merge with no cluster: the run is green and reports GKE as skipped | Actions, `deploy` | `07_cluster_down.log` |
| Live race on GKE | a runner rehearsal (`--replay`) with the cluster up; `/api/live/status` of both sites names the same session | [LIVE_CLOUD.md](../../../deploy/LIVE_CLOUD.md) | `08_live_on_gke.log` |
| Clean-up | `make k8s-down`, then `gcloud container clusters list` is empty | as written | `09_one_command_down.log` |

Room on two nodes, to note in `03_scale_up_down.log` before scaling:

```bash
kubectl describe nodes | grep -A 7 "Allocated resources"     # CPU already requested on each node
kubectl top pods -n whylap                                    # what the pods really use
```

If the fourth copy stays `Pending` ("Insufficient cpu"), record that too: it is the same limit the
MS4 log met at the fifth copy on three nodes ([docs/kubernetes.md](../../kubernetes.md), CPU request).
