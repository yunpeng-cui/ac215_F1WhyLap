# MS5 evidence: Kubernetes

What MS5 asks for on Kubernetes, and the file that shows it. The three logs were recorded on
2026-12-11 against the running cluster (`make k8s-up`). Each starts with the date and the commit
and shows every command, on a line starting with `$`, before its output, so the commands used are
in the logs themselves.

| MS5 requirement | Shown by |
|---|---|
| Deploy the application to a Kubernetes cluster | [01_deploy_https.log](01_deploy_https.log): the nodes, the Deployment and its pods, the Service, the Gateway with its address, `/healthz` answering 200 over HTTPS on the fixed name |
| Demonstrate basic scaling by hand, with the commands used, and screenshots or logs | [02_scale_up_down.log](02_scale_up_down.log): `kubectl scale ... --replicas=3`, the seconds until all copies were ready, the node of every pod, then back to 2. Screenshots of the GKE Workloads page at 3 and at 2 pods: [screenshots/](screenshots/) |
| Deploy updates to the cluster upon merging changes into `main`, by GitHub Actions | [03_cd_deploy_on_merge.log](03_cd_deploy_on_merge.log): the green run of `.github/workflows/deploy.yml` for a real merge, what its step "Check the rollout on the cluster" printed, the two Cloud Builds of that commit (one for the image and Cloud Run, one for the cluster) and the Deployment's revision history. Screenshot of the run's summary: [screenshots/](screenshots/) |

Screenshots ([screenshots/](screenshots/)), taken on 2026-12-11 between the scale commands of the second log:

| File | Shows |
|---|---|
| `replica3_p1.png` | GKE console, Deployment `whylap-app` after scaling up: 3 updated, 3 ready, 3 available, 0 unavailable |
| `replica3_p2.png` | the same moment, lower on the page: the three pods, all Running, the third created by the scale command |
| `replica2_p1.png` | after scaling down: 2 updated, 2 ready, 2 available |
| `replica2_p2.png` | the two pods left, and the image they run (`demo:1c9576c`) |
| `deploy_successful.png` | GitHub Actions, `deploy` run #3 for the merge `1c9576c`: Cloud Run and GKE both "on" and "success" |

How each part works: [docs/guides/kubernetes.md](../../guides/kubernetes.md) (cluster, address, scaling) and
[docs/guides/deployment.md](../../guides/deployment.md) (deploy on merge, switching platforms). The recordings of
the first cluster, from MS4, are in [../ms4-k8s](../ms4-k8s/): self-healing after a deleted pod and
a stopped container is shown there and was not recorded again.

Why 3 and not more: a first recording asked for 4 copies, and the fourth stayed `Pending` with
"Insufficient cpu". Next to GKE's own pods, two `e2-medium` nodes have room for three
([docs/guides/kubernetes.md](../../guides/kubernetes.md), scaling by hand, has the measured numbers). The log
starts with what each node had already promised, so the limit can be read off it.
