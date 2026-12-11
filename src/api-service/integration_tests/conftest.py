"""Start the real API, over real HTTP, against the synthetic artifacts in `fixture_data.py`.

This is the integration suite that runs on every pull request with no secrets (MS5). It differs
from `tests/` in two ways:

* Data: `tests/` reads the real DVC-restored artifacts and needs GCP_SA_KEY. This suite builds a
  small artifact tree in a temporary folder, so it always runs.
* Transport: `tests/` calls the app in memory through FastAPI's TestClient. This suite starts
  uvicorn on a free localhost port and sends real HTTP requests with httpx, so routing, middleware,
  serialisation, status codes and headers are all exercised the way a browser meets them.

uvicorn runs in a background thread of the pytest process (not a subprocess) so that coverage.py
sees the server's lines - the coverage this suite reports is the coverage of the running service.

The environment has to be set before `main` is imported, because `main.py` reads its artifact
paths at import time. That is why this lives in its own folder, run by its own pytest command:
`tests/` imports `main` with the real paths, and one process cannot hold both.

The only thing replaced is OpenF1's session calendar (`main._openf1`), which would otherwise be a
call to the public internet. The Race Agent's language model is replaced per test, the same way
`tests/test_agent.py` does it.
"""

from __future__ import annotations

import os
import socket
import sys
import tempfile
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path

import httpx
import pytest

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))  # src/api-service, for `import main`

import fixture_data  # noqa: E402

if "main" in sys.modules:
    raise RuntimeError(
        "`main` was imported before the synthetic artifacts were set up, so it is reading the real "
        "paths. Run this folder on its own: `uv run pytest integration_tests`."
    )

_ROOT = Path(tempfile.mkdtemp(prefix="whylap-api-fixture-"))
os.environ.update(fixture_data.build(_ROOT))
for _name in ("WHYLAP_DEMO_PASSWORD", "WHYLAP_DEMO_PASSWORD_SHA256", "DEEPSEEK_API_KEY"):
    os.environ.pop(_name, None)

import main  # noqa: E402  (must come after the environment above)
import uvicorn  # noqa: E402


class FakeOpenF1:
    """Stands in for the OpenF1 client: one session on now, two coming up."""

    def get(self, endpoint, **params):
        assert endpoint == "sessions"
        now = datetime.now(timezone.utc)

        def session(key, name, start_in_h, length_h=2):
            start = now + timedelta(hours=start_in_h)
            return {
                "session_key": key, "session_name": name, "session_type": name, "circuit_short_name": "Fixture",
                "country_name": "Nowhere", "meeting_name": "Fixture Grand Prix",
                "date_start": start.isoformat(), "date_end": (start + timedelta(hours=length_h)).isoformat(),
            }  # fmt: skip

        return [session(1, "Practice 1", -1), session(2, "Qualifying", 20), session(3, "Race", 44), {"bad": "row"}]


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


@pytest.fixture(scope="session")
def server():
    """The running service. Yields its base URL; shuts it down after the last test."""
    main._openf1.cache_clear()
    main._session_calendar.cache_clear()
    original = main._openf1
    main._openf1 = lambda: FakeOpenF1()
    port = _free_port()
    config = uvicorn.Config(main.app, host="127.0.0.1", port=port, log_level="warning", lifespan="on")
    instance = uvicorn.Server(config)
    thread = threading.Thread(target=instance.run, daemon=True)
    thread.start()
    base = f"http://127.0.0.1:{port}"
    deadline = time.monotonic() + 30
    while time.monotonic() < deadline:
        try:
            if httpx.get(f"{base}/healthz", timeout=1).status_code in (200, 503):
                break
        except httpx.HTTPError:
            time.sleep(0.1)
    else:
        raise RuntimeError("uvicorn did not start within 30 s")
    yield base
    instance.should_exit = True
    thread.join(timeout=10)
    main._openf1 = original


@pytest.fixture
def api(server):
    """An httpx client bound to the running service."""
    with httpx.Client(base_url=server, timeout=10) as client:
        yield client


@pytest.fixture(scope="session")
def fixture_root() -> Path:
    return _ROOT
