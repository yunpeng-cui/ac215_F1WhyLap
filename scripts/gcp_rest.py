"""The handful of Google Cloud calls the race-day automation makes, as plain HTTPS.

    Cloud Tasks    create one named, timed task          (the race-day timers)
    Cloud Run      run a job with environment overrides  (start the live runner)
    Cloud Build    run a trigger with substitutions      (make k8s-up / make k8s-down)
    Cloud Storage  create-if-absent, read, replace, delete one small object   (the runner lock)

Why not the google-cloud-* client libraries: the runner image is the retrain image, and five
client libraries for six REST calls is a lot of new surface in an image that already works.
`httpx` is in every package already. Inside Cloud Run the access token comes from the metadata
server, which is what the client libraries do under the hood as well.

Nothing here runs on a laptop unless someone sets `WHYLAP_GCP_PROJECT`: `Settings.enabled` is the
switch, and `live_runner.py auto` and `live_planner.py` both check it before calling anything.
"""

from __future__ import annotations

import base64
import json
import os
import time
from dataclasses import dataclass
from urllib.parse import quote

import httpx

METADATA_TOKEN_URL = "http://metadata.google.internal/computeMetadata/v1/instance/service-accounts/default/token"
CLOUD_PLATFORM_SCOPE = "https://www.googleapis.com/auth/cloud-platform"
TIMEOUT_S = 30.0


class GcpError(RuntimeError):
    pass


@dataclass(frozen=True)
class Settings:
    """Where the automation lives. Read from the environment, so the same image serves every job.

    The defaults are the names the setup guide (deploy/LIVE_AUTOMATION_SETUP.md) creates; a value
    in the environment wins. `project` has no default on purpose: without it nothing in this
    module touches Google Cloud, which is what a laptop run wants.
    """

    project: str = ""
    region: str = "us-east1"
    queue: str = "whylap-live"
    automation_sa: str = ""  # whylap-live-auto@<project>.iam.gserviceaccount.com
    runner_job: str = "whylap-live-runner"
    k8s_trigger: str = ""  # Cloud Build trigger running cloudbuild.k8s.yaml; empty = no cluster steps
    k8s_trigger_region: str = "global"
    data_bucket: str = "ac215-f1whylap-data"

    @property
    def enabled(self) -> bool:
        return bool(self.project)

    @classmethod
    def from_env(cls) -> Settings:
        project = os.getenv("WHYLAP_GCP_PROJECT", "")
        return cls(
            project=project,
            region=os.getenv("WHYLAP_GCP_REGION", cls.region),
            queue=os.getenv("WHYLAP_TASKS_QUEUE", cls.queue),
            automation_sa=os.getenv(
                "WHYLAP_AUTOMATION_SA", f"whylap-live-auto@{project}.iam.gserviceaccount.com" if project else ""
            ),
            runner_job=os.getenv("WHYLAP_RUNNER_JOB", cls.runner_job),
            k8s_trigger=os.getenv("WHYLAP_K8S_TRIGGER", cls.k8s_trigger),
            k8s_trigger_region=os.getenv("WHYLAP_K8S_TRIGGER_REGION", cls.k8s_trigger_region),
            data_bucket=os.getenv("WHYLAP_DATA_BUCKET", cls.data_bucket),
        )

    # The two URLs a timer calls. Built here so the planner and the runner cannot disagree.
    def run_job_url(self) -> str:
        return (
            f"https://run.googleapis.com/v2/projects/{self.project}/locations/{self.region}/jobs/{self.runner_job}:run"
        )

    def build_trigger_url(self) -> str:
        return (
            f"https://cloudbuild.googleapis.com/v1/projects/{self.project}/locations/"
            f"{self.k8s_trigger_region}/triggers/{self.k8s_trigger}:run"
        )


def metadata_token(http: httpx.Client) -> str:
    """An access token for the service account this Cloud Run job runs as."""
    response = http.get(METADATA_TOKEN_URL, headers={"Metadata-Flavor": "Google"}, timeout=TIMEOUT_S)
    if response.status_code != 200:
        raise GcpError(f"metadata server returned HTTP {response.status_code}; is this running on Google Cloud?")
    return response.json()["access_token"]


def run_job_body(session_key: int, scheduled_stamp: str = "") -> dict:
    """Start the runner for one session. The key travels as an environment override, so the job's
    own command (which pulls the model bundle first) stays whatever the job definition says.

    `scheduled_stamp` is the start the timers were named after (YYYYMMDDHHMM). If the race has
    moved by the time the runner wakes, it uses it to cancel the cluster timers set for the old time.
    """
    env = [{"name": "WHYLAP_SESSION_KEY", "value": str(session_key)}]
    if scheduled_stamp:
        env.append({"name": "WHYLAP_SCHEDULED_START", "value": scheduled_stamp})
    return {"overrides": {"containerOverrides": [{"env": env}]}}


def build_trigger_body(action: str, branch: str = "main") -> dict:
    if action not in {"up", "down"}:
        raise ValueError(f"k8s action must be 'up' or 'down', not {action!r}")
    return {"source": {"branchName": branch, "substitutions": {"_ACTION": action}}}


class Gcp:
    """Authenticated calls. `http` and `token` are injectable so the tests never touch a network."""

    def __init__(self, settings: Settings, http: httpx.Client | None = None, token: str | None = None):
        self.settings = settings
        self.http = http or httpx.Client(timeout=TIMEOUT_S)
        self._token = token
        self._token_at = 0.0

    def _headers(self) -> dict[str, str]:
        # Metadata tokens last an hour; refresh well inside that. A race runs about three.
        if self._token is None or (self._token_at and time.monotonic() - self._token_at > 1800):
            self._token = metadata_token(self.http)
            self._token_at = time.monotonic()
        return {"Authorization": f"Bearer {self._token}"}

    def _call(self, method: str, url: str, ok: tuple[int, ...] = (200,), **kwargs) -> httpx.Response:
        response = self.http.request(method, url, headers={**self._headers(), **kwargs.pop("headers", {})}, **kwargs)
        if response.status_code not in ok:
            raise GcpError(f"{method} {url.split('?')[0]} -> HTTP {response.status_code}: {response.text[:300]}")
        return response

    # ---------- Cloud Tasks ----------

    def create_task(self, name: str, fire_at_rfc3339: str, url: str, body: dict) -> bool:
        """Create one timer. Returns False when a task of that name already exists.

        The name is the whole duplicate protection: Cloud Tasks refuses a second task with a name
        it has seen recently (HTTP 409), so running the planner twice cannot start two runners.
        The task calls a Google API, so it carries an OAuth token (not an OIDC one) for the
        automation account.
        """
        s = self.settings
        parent = f"projects/{s.project}/locations/{s.region}/queues/{s.queue}"
        task = {
            "task": {
                "name": f"{parent}/tasks/{name}",
                "scheduleTime": fire_at_rfc3339,
                "httpRequest": {
                    "httpMethod": "POST",
                    "url": url,
                    "headers": {"Content-Type": "application/json"},
                    "body": base64.b64encode(json.dumps(body).encode()).decode(),
                    "oauthToken": {"serviceAccountEmail": s.automation_sa, "scope": CLOUD_PLATFORM_SCOPE},
                },
            }
        }
        response = self._call("POST", f"https://cloudtasks.googleapis.com/v2/{parent}/tasks", ok=(200, 409), json=task)
        return response.status_code == 200

    def delete_task(self, name: str) -> bool:
        """Cancel one timer by name. False when it is already gone (fired, or never created)."""
        s = self.settings
        url = f"https://cloudtasks.googleapis.com/v2/projects/{s.project}/locations/{s.region}/queues/{s.queue}/tasks/{name}"
        return self._call("DELETE", url, ok=(200, 404)).status_code == 200

    # ---------- Cloud Build ----------

    def run_k8s(self, action: str) -> None:
        """`make k8s-up` or `make k8s-down`, run by Cloud Build. Returns once the build is queued."""
        if not self.settings.k8s_trigger:
            return
        self._call("POST", self.settings.build_trigger_url(), json=build_trigger_body(action))

    # ---------- Cloud Storage (the lock) ----------

    def _object_url(self, name: str) -> str:
        return f"https://storage.googleapis.com/storage/v1/b/{self.settings.data_bucket}/o/{quote(name, safe='')}"

    def read_object(self, name: str) -> tuple[dict, int] | None:
        """The JSON body of a small object and its generation, or None if there is none."""
        meta = self._call("GET", self._object_url(name), ok=(200, 404))
        if meta.status_code == 404:
            return None
        generation = int(meta.json()["generation"])
        body = self._call("GET", self._object_url(name), params={"alt": "media", "generation": generation})
        return json.loads(body.content or b"{}"), generation

    def write_object(self, name: str, body: dict, if_generation: int) -> int | None:
        """Write only if the object is still at `if_generation` (0 = only if it does not exist).

        Returns the new generation, or None when someone else got there first (HTTP 412). This is
        what makes the lock a lock: two runners racing for it cannot both see their write succeed.
        """
        url = (
            f"https://storage.googleapis.com/upload/storage/v1/b/{self.settings.data_bucket}/o"
            f"?uploadType=media&name={quote(name, safe='')}&ifGenerationMatch={if_generation}"
        )
        response = self._call(
            "POST", url, ok=(200, 412), content=json.dumps(body).encode(), headers={"Content-Type": "application/json"}
        )
        return None if response.status_code == 412 else int(response.json()["generation"])

    def delete_object(self, name: str, if_generation: int) -> None:
        self._call("DELETE", self._object_url(name), ok=(204, 404, 412), params={"ifGenerationMatch": if_generation})
