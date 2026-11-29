"""The whole Kubernetes deployment of WhyLap, described as code.

    pulumi preview   show what would be created, changed or deleted (changes nothing)
    pulumi up        make Google Cloud and the cluster match this file
    pulumi destroy   delete everything this file created

Use the Makefile targets (k8s-up, k8s-preview, k8s-down): they set the state bucket for you.
Pulumi remembers what it created in a "stack" (here: dev), stored in a Cloud Storage bucket, so a
second `pulumi up` changes only what differs, and `pulumi destroy` removes exactly these things.

What it creates, in this order:

    1. the GKE cluster and its machines                      (Google Cloud)
    2. the namespace                                         (k8s/namespace.yaml)
    3. the Secret with the demo password and API keys        (copied from the Cloud Run service)
    4. the app: ServiceAccount, Deployment, Service, PodDisruptionBudget  (k8s/*.yaml, release image)

The app's manifests stay plain YAML in k8s/, the usual Kubernetes format; this file reads them
and only fills in the image. "Release" means the image the Cloud Run service is serving now,
which is what Cloud Build built from the last merge to main.
"""

import hashlib
import os
from pathlib import Path

import pulumi
import pulumi_gcp as gcp
import pulumi_kubernetes as k8s
import yaml

REPO = Path(__file__).resolve().parents[2]
MANIFESTS = REPO / "k8s"
NAMESPACE = "whylap"
# Settings the app reads as environment variables and that must not be in git
SECRET_KEYS = [
    "WHYLAP_DEMO_USER",
    "WHYLAP_DEMO_PASSWORD_SHA256",
    "DEEPSEEK_API_KEY",
    "OPENF1_USERNAME",
    "OPENF1_PASSWORD",
]

# ---------- settings (Pulumi.dev.yaml) ----------
config = pulumi.Config()
cluster_name = config.get("clusterName") or "whylap-k8s"
node_count = config.get_int("nodeCount") or 3
machine_type = config.get("machineType") or "e2-medium"
disk_size_gb = config.get_int("diskSizeGb") or 30
run_service = config.get("cloudRunService") or "whylap-demo"
run_region = config.get("cloudRunRegion") or "us-east1"

gcp_config = pulumi.Config("gcp")
project = gcp_config.require("project")
zone = gcp_config.require("zone")


# ---------- the release: read from the running Cloud Run service ----------
service = gcp.cloudrunv2.get_service(name=run_service, location=run_region, project=project)
container = service.templates[0].containers[0]

# K8S_IMAGE (make k8s-up K8S_IMAGE=...) deploys a chosen image; otherwise the release image.
# The image must have the /healthz route the Kubernetes probes call (every release since
# 2026-11-21 does). It cannot be checked on the Cloud Run site: Cloud Run reserves that path
# and answers it with its own 404 page, so the request never reaches the app there.
image = os.environ.get("K8S_IMAGE") or container.image

# The secret settings of that service. `Output.secret` keeps the values out of logs and previews
# and stores them encrypted in the Pulumi state.
secret_values = {env.name: env.value for env in container.envs if env.name in SECRET_KEYS and env.value}
# A fingerprint of the secrets, put on the pods below: when a secret changes the fingerprint
# changes, and Kubernetes replaces the pods so they pick up the new value. No change, no restart.
secret_fingerprint = hashlib.sha256(repr(sorted(secret_values.items())).encode()).hexdigest()[:16]


# ---------- 1. the cluster (Google Cloud) ----------
# The control plane that schedules pods and keeps the wanted number running. GKE insists on
# creating a node pool with the cluster; that default pool is removed at once and the machines
# are defined separately below, so their number and size can change without recreating the cluster.
cluster = gcp.container.Cluster(
    "cluster",
    name=cluster_name,
    location=zone,  # a single zone, not a region: one control plane
    initial_node_count=1,
    remove_default_node_pool=True,
    release_channel={"channel": "REGULAR"},  # Google picks and patches the Kubernetes version
    deletion_protection=False,  # without this `pulumi destroy` is refused
    # The Live page reads live race files from the data bucket, as on Cloud Run. Two GKE features
    # make that possible: Workload Identity, so a pod can be given its own Google identity (the
    # Kubernetes service account in k8s/serviceaccount.yaml), and the Cloud Storage FUSE driver,
    # which mounts a bucket folder into a pod. The bucket permission itself is granted once, by
    # hand, and survives `make k8s-down` - see deploy/LIVE_AUTOMATION_SETUP.md, step 7.
    workload_identity_config={"workload_pool": f"{project}.svc.id.goog"},
    addons_config={"gcs_fuse_csi_driver_config": {"enabled": True}},
)

# The machines (nodes) the pods run on
nodes = gcp.container.NodePool(
    "nodes",
    name="default-pool",
    cluster=cluster.name,
    location=zone,
    node_count=node_count,
    node_config={
        "machine_type": machine_type,
        "disk_size_gb": disk_size_gb,
        # What the machines may call on Google Cloud: pull images from Artifact Registry
        # (read-only storage) and write logs and metrics. Same as gcloud's `gke-default` scopes.
        "oauth_scopes": [
            "https://www.googleapis.com/auth/devstorage.read_only",
            "https://www.googleapis.com/auth/logging.write",
            "https://www.googleapis.com/auth/monitoring",
            "https://www.googleapis.com/auth/service.management.readonly",
            "https://www.googleapis.com/auth/servicecontrol",
            "https://www.googleapis.com/auth/trace.append",
        ],
        # Pods ask GKE, not the machine, for their Google identity (needed by Workload Identity)
        "workload_metadata_config": {"mode": "GKE_METADATA"},
    },
    management={"auto_repair": True, "auto_upgrade": True},  # replace broken machines, keep them patched
)

# How to log in to the cluster: its address, its certificate, and gcloud's plugin for the token.
# This is the same content `gcloud container clusters get-credentials` writes to ~/.kube/config.
kubeconfig = pulumi.Output.all(cluster.name, cluster.endpoint, cluster.master_auth.cluster_ca_certificate).apply(
    lambda args: yaml.safe_dump(
        {
            "apiVersion": "v1",
            "kind": "Config",
            "current-context": args[0],
            "clusters": [
                {"name": args[0], "cluster": {"server": f"https://{args[1]}", "certificate-authority-data": args[2]}}
            ],
            "contexts": [{"name": args[0], "context": {"cluster": args[0], "user": args[0]}}],
            "users": [
                {
                    "name": args[0],
                    "user": {
                        "exec": {
                            "apiVersion": "client.authentication.k8s.io/v1beta1",
                            "command": "gke-gcloud-auth-plugin",
                            "provideClusterInfo": True,
                            "installHint": "gcloud components install gke-gcloud-auth-plugin",
                        }
                    },
                }
            ],
        }
    )
)

# Everything below is created inside the cluster, through this connection, once the machines exist
in_cluster = pulumi.ResourceOptions(
    provider=k8s.Provider("gke", kubeconfig=kubeconfig, opts=pulumi.ResourceOptions(depends_on=[nodes]))
)


def manifest(name: str) -> dict:
    """One Kubernetes object, read from k8s/<name>.yaml."""
    return yaml.safe_load((MANIFESTS / f"{name}.yaml").read_text())


# ---------- 2. the namespace ----------
namespace = k8s.yaml.v2.ConfigGroup("namespace", objs=[manifest("namespace")], opts=in_cluster)

# ---------- 3. the Secret ----------
# Created before the app, because a pod reads its environment only when it starts
secret = k8s.core.v1.Secret(
    "secrets",
    metadata={"name": "whylap-secrets", "namespace": NAMESPACE},
    string_data=pulumi.Output.secret(secret_values),
    opts=pulumi.ResourceOptions.merge(in_cluster, pulumi.ResourceOptions(depends_on=[namespace])),
)

# ---------- 4. the app ----------
deployment = manifest("deployment")
pod_template = deployment["spec"]["template"]
pod_template["spec"]["containers"][0]["image"] = image  # replace the placeholder with the release image
pod_template["metadata"].setdefault("annotations", {})["whylap/secret-fingerprint"] = secret_fingerprint

# Pulumi waits here until every pod is ready and the Service has its public IP
app = k8s.yaml.v2.ConfigGroup(
    "app",
    objs=[manifest("serviceaccount"), deployment, manifest("service"), manifest("pdb")],
    opts=pulumi.ResourceOptions.merge(in_cluster, pulumi.ResourceOptions(depends_on=[secret])),
)

# The public IP the load balancer gave the Service
public_ip = app.resources.apply(
    lambda resources: (
        next(r for r in resources if isinstance(r, k8s.core.v1.Service)).status.load_balancer.ingress[0].ip
    )
)

# ---------- printed after `pulumi up` ----------
pulumi.export("url", pulumi.Output.concat("http://", public_ip))
pulumi.export("image", image)
pulumi.export("cluster_name", cluster.name)
pulumi.export("node_count", nodes.node_count)
# Run this once to point kubectl at the cluster (`make k8s-up` does it for you)
pulumi.export(
    "get_credentials",
    pulumi.Output.concat(
        "gcloud container clusters get-credentials ", cluster.name, " --zone ", zone, " --project ", project
    ),
)
