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
    5. the public entry: Gateway (HTTPS), routes, health check and timeout policies  (k8s/gateway.yaml)

The app's manifests stay plain YAML in k8s/, the usual Kubernetes format; this file reads them
and only fills in the image. "Release" means the image Cloud Build built from the last merge to
main and tagged `release` in Artifact Registry. It no longer comes from the Cloud Run service, so
the cluster gets the newest build even while Cloud Run is switched off (`make cloudrun-off`).

Not created here, because they must outlive `pulumi destroy`: the fixed name
(whylap.endpoints.<project>.cloud.goog) and its certificate. `make k8s-init` creates them once,
`make k8s-up` points the name at the new Gateway, `make k8s-down` parks it (deploy/platforms.sh).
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
node_count = config.get_int("nodeCount") or 2
machine_type = config.get("machineType") or "e2-medium"
disk_size_gb = config.get_int("diskSizeGb") or 20
disk_type = config.get("diskType") or "pd-standard"
spot = config.get_bool("spot") or False
run_service = config.get("cloudRunService") or "whylap-demo"
run_region = config.get("cloudRunRegion") or "us-east1"
# Where Cloud Build pushes the app image: <region>-docker.pkg.dev/<project>/<repository>/<name>
image_repository = config.get("imageRepository") or "whylap"
image_name = config.get("imageName") or "demo"
release_tag = config.get("releaseTag") or "release"

gcp_config = pulumi.Config("gcp")
project = gcp_config.require("project")
zone = gcp_config.require("zone")

# The fixed public name. The Makefile owns it (K8S_HOST) because it also points the name at the
# Gateway after `pulumi up`; here it is only printed.
host = os.environ.get("K8S_HOST") or f"whylap.endpoints.{project}.cloud.goog"


# ---------- the Cloud Run service: where the secret settings are kept ----------
# The service definition is read even while Cloud Run is switched off (`make cloudrun-off` only
# closes its public entry). If the service was deleted, the secrets went with it.
try:
    service = gcp.cloudrunv2.get_service(name=run_service, location=run_region, project=project)
except Exception as exc:
    raise RuntimeError(
        f"Cloud Run service {run_service} cannot be read. It holds the demo password and API keys this "
        "cluster copies; switch Cloud Run off with `make cloudrun-off`, never by deleting the service."
    ) from exc
container = service.templates[0].containers[0]


# ---------- the release image ----------
def release_image() -> tuple[str, str]:
    """The image to run and where the choice came from.

    1. K8S_IMAGE (make k8s-up K8S_IMAGE=...): a chosen image; the deploy after a merge passes the
       image of that commit.
    2. The `release` tag in Artifact Registry, moved by Cloud Build on every merge to main. It is
       resolved to its digest here: a tag that moves does not change a Deployment, a digest does,
       so running `make k8s-up` again after a new release rolls it out.
    3. Before the first build that sets the tag: the image the Cloud Run service has.

    The image must have the /healthz route the Kubernetes probes call (every release since
    2026-11-21 does).
    """
    chosen = os.environ.get("K8S_IMAGE")
    if chosen:
        return chosen, "K8S_IMAGE"
    try:
        found = gcp.artifactregistry.get_docker_image(
            location=run_region,
            repository_id=image_repository,
            image_name=f"{image_name}:{release_tag}",
            project=project,
        )
        return found.self_link, f"tag {release_tag}"
    except Exception as exc:  # no such tag yet, or no read access to Artifact Registry
        pulumi.log.warn(
            f"no image tagged {release_tag!r} could be read ({str(exc).splitlines()[0][:200]}); "
            f"using the image of the Cloud Run service {run_service} instead"
        )
        return container.image, f"Cloud Run service {run_service}"


image, image_source = release_image()

# The secret settings of the Cloud Run service. `Output.secret` keeps the values out of logs and
# previews and stores them encrypted in the Pulumi state.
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
    # The public entry is a Gateway (k8s/gateway.yaml): GKE turns it into a Google load balancer
    # that serves HTTPS. That needs the Gateway API switched on, and pods that have addresses of
    # the network itself ("VPC native"), so the load balancer can send traffic straight to them.
    gateway_api_config={"channel": "CHANNEL_STANDARD"},
    networking_mode="VPC_NATIVE",
    ip_allocation_policy={"stack_type": "IPV4"},  # address ranges for pods and services: chosen by GKE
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
        "disk_type": disk_type,
        # Spot machines cost about half and can be taken back by Google at short notice. With two
        # copies on two machines the site survives losing one. Off by default (Pulumi.dev.yaml).
        "spot": spot,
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


def manifests(name: str) -> list[dict]:
    """Every Kubernetes object in k8s/<name>.yaml, for a file that holds several."""
    return [doc for doc in yaml.safe_load_all((MANIFESTS / f"{name}.yaml").read_text()) if doc]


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

# Pulumi waits here until every pod is ready
app = k8s.yaml.v2.ConfigGroup(
    "app",
    objs=[manifest("serviceaccount"), deployment, manifest("service"), manifest("pdb")],
    opts=pulumi.ResourceOptions.merge(in_cluster, pulumi.ResourceOptions(depends_on=[secret])),
)

# ---------- 5. the public entry ----------
# Gateway, routes and the two policies. Created after the app, and so deleted before it and before
# the cluster: deleting the Gateway is what removes the Google load balancer, and a cluster deleted
# with its Gateway still in place can leave that load balancer behind, still costing money.
# Pulumi does not wait for the load balancer here; `make k8s-up` does, then points the name at it.
edge = k8s.yaml.v2.ConfigGroup(
    "edge",
    objs=manifests("gateway"),
    opts=pulumi.ResourceOptions.merge(in_cluster, pulumi.ResourceOptions(depends_on=[app])),
)

# ---------- printed after `pulumi up` ----------
pulumi.export("url", f"https://{host}")
pulumi.export("host", host)
pulumi.export("image", image)
pulumi.export("image_source", image_source)
pulumi.export("cluster_name", cluster.name)
pulumi.export("node_count", nodes.node_count)
# Run this once to point kubectl at the cluster (`make k8s-up` does it for you)
pulumi.export(
    "get_credentials",
    pulumi.Output.concat(
        "gcloud container clusters get-credentials ", cluster.name, " --zone ", zone, " --project ", project
    ),
)
