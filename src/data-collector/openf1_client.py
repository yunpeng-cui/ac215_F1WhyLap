"""Rate limited HTTP client for the OpenF1 REST API (https://openf1.org).

Without credentials the free Community tier serves historical sessions from 2023 onwards.
With OPENF1_USERNAME / OPENF1_PASSWORD it also serves live sessions (from 30 minutes before
a session starts until 30 minutes after it ends) and doubles the rate limits.

Access tokens expire after one hour, so this client refreshes them before they run out.
Credentials and tokens are never printed or logged.
"""

import locale
import os
import threading
import time
from collections import deque
from urllib.parse import urlencode

import httpx


# The only names this module will take from `.env`. It is an allowlist and not a filter on
# everything found there, because `.env` also carries `DATA_ROOT=/data` - a POSIX path that is
# wrong on this laptop - and the scripts resolve their data roots from the environment. Loading
# the file wholesale therefore silently moved every path the moment it was introduced, which is
# a much larger change than supplying a password. Credentials are the problem being solved here.
#
# `DEEPSEEK_API_KEY` is on the list although this module never uses it: the API service loads
# this file for its OpenF1 credentials, and without the key on the list the Race Agent reports
# itself unconfigured even when the key is sitting in `.env` beside the others. One place to put
# a secret beats two. An allowlist that names the wrong provider is a silent "not configured"
# nobody can explain, so it has to be changed with the agent and not after it.
ENV_KEYS = (
    "OPENF1_USERNAME", "OPENF1_PASSWORD", "OPENF1_BASE_URL",
    "DEEPSEEK_API_KEY", "DEEPSEEK_MODEL", "DEEPSEEK_BASE_URL",
)  # fmt: skip


def load_env(path: str | None = None, keys: tuple[str, ...] = ENV_KEYS) -> None:
    """Put the OpenF1 credentials from the repository's `.env` into the environment.

    This client reads its credentials from the environment and nothing was putting them there,
    so every documented command worked only for whoever had exported them by hand. That stays
    invisible all week, because OpenF1 serves past sessions anonymously - and then, from thirty
    minutes before a session starts until it ends, it restricts *everything* to authenticated
    callers. So the collector runs fine for days and returns 401 for every request at exactly
    the moment it is needed. Found at 18:00 UTC with FP1 due at 18:30.

    Loading it here rather than in each script means every entry point is covered: the entry
    list, the live session, the replay track builder and the runner all go through this module.
    The shell still wins over the file, and no value is ever printed.
    """
    if path is None:
        path = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), ".env")
    if not os.path.exists(path):
        return
    # `.env` is not always UTF-8, and it is not always *one* encoding either.
    #
    # On Windows the file is usually written UTF-8 once and then appended to by whatever shell is
    # at hand. Windows PowerShell 5.1 writes UTF-16LE for `>>` and `Out-File`, and `Add-Content`
    # writes the system ANSI codepage (GBK on this machine). So a UTF-8 file grows a UTF-16 line,
    # and no single encoding reads the whole thing.
    #
    # Decoding the file as one blob makes that worse rather than better: GBK is multi-byte, so one
    # stray byte swallows the next and every character after it shifts. That is not theoretical -
    # it turned a perfectly good API key into CJK text, and the only symptom was the agent failing
    # with `UnicodeEncodeError` from inside the HTTP header, nowhere near the file it came from.
    #
    # So each line is decoded on its own. Damage stays on the line that has it, NUL bytes are
    # dropped first (which collapses an appended UTF-16 line back to ASCII, and cannot affect
    # UTF-8 content, where NUL does not occur), and a key - always ASCII - survives all of it.
    try:
        raw = open(path, "rb").read()
    except OSError:
        # A missing or unreadable .env is not an error: the environment may already carry
        # everything, which is how this runs anywhere other than a laptop.
        return

    suspect: list[str] = []

    def decode(chunk: bytes) -> str:
        chunk = chunk.replace(bytes([0]), b"").strip(bytes([13]))
        for encoding in ("utf-8-sig", locale.getpreferredencoding(False), "latin-1"):
            try:
                text = chunk.decode(encoding)
            except (UnicodeDecodeError, LookupError):
                continue
            if encoding != "utf-8-sig":  # recorded on success, not on the attempt
                # Name the variable, not the line number: a reader has to know *which* value may
                # have been mangled, and a bare count sends them looking through the whole file.
                # The name is safe to print; the value it carries never is.
                suspect.append(text.split("=", 1)[0].strip() or "a line with no name")
            return text
        return ""

    lines = [decode(chunk) for chunk in raw.split(bytes([10]))]
    if suspect:
        # A fallback decode of a multi-byte codepage shifts every character after the offending
        # byte, so the value on such a line can be read without error and still be wrong. That is
        # how a good API key arrived at the HTTP layer as CJK text. Worth a line on stdout.
        print(f"  [env] {path} is not valid UTF-8 throughout. These were read with a fallback and "
              f"may be mangled: {', '.join(suspect)}. Rewrite the file as UTF-8.", flush=True)  # fmt: skip
    for line in lines:
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        name, value = line.split("=", 1)
        name = name.strip()
        # The shell wins only when it actually supplies a value. `setdefault` would treat
        # a name that is present but **empty** as already set and silently skip the file -
        # and an empty `DEEPSEEK_API_KEY` is exactly what some tooling exports into the
        # environment. The symptom is the worst kind: the key is in `.env`, the file parses,
        # and the agent still reports itself unconfigured with nothing to explain why.
        if name in keys and not os.environ.get(name):
            os.environ[name] = value.strip().strip('"').strip("'")


load_env()

BASE_URL = os.getenv("OPENF1_BASE_URL", "https://api.openf1.org").rstrip("/")
TOKEN_URL = f"{BASE_URL}/token"
API_URL = f"{BASE_URL}/v1"

# Published limits: 3/s and 30/min free, 6/s and 60/min for sponsors. Stay just under them,
# because the server counts arrival time and a burst that looks fine here can still be rejected.
ANONYMOUS_LIMITS = (3, 30)
SPONSOR_LIMITS = (6, 60)
RATE_LIMIT_MARGIN = 0.9

TOKEN_REFRESH_MARGIN_S = 300  # get a new token this long before the old one expires
REQUEST_TIMEOUT_S = 60
MAX_ATTEMPTS = 4  # on 429 and 5xx; 4xx other than 429 is a real error and is raised at once
BACKOFF_BASE_S = 2.0


class OpenF1Error(RuntimeError):
    """The API answered with an error that retrying will not fix."""


class RateLimiter:
    """Allow at most `per_second` and `per_minute` requests, sleeping when either would be exceeded."""

    def __init__(self, per_second: float, per_minute: float):
        self.per_second = max(per_second, 0.1)
        self.per_minute = max(per_minute, 1)
        self._calls: deque[float] = deque()
        self._lock = threading.Lock()

    def _wait_for(self, now: float) -> float:
        """Seconds to wait before another call fits inside both windows (0 when it fits now)."""
        while self._calls and now - self._calls[0] > 60:
            self._calls.popleft()
        waits = [0.0]
        recent_second = [t for t in self._calls if now - t <= 1]
        if len(recent_second) >= self.per_second:
            waits.append(1 - (now - recent_second[-int(self.per_second)]))
        if len(self._calls) >= self.per_minute:
            waits.append(60 - (now - self._calls[-int(self.per_minute)]))
        return max(waits)

    def acquire(self) -> None:
        while True:
            with self._lock:
                now = time.monotonic()
                wait = self._wait_for(now)
                if wait <= 0:
                    self._calls.append(now)
                    return
            time.sleep(min(wait, 60))


class OpenF1Client:
    """Thin wrapper over the OpenF1 endpoints: authentication, rate limiting and retries."""

    def __init__(self, username: str | None = None, password: str | None = None, verbose: bool = False):
        self._username = (username if username is not None else os.getenv("OPENF1_USERNAME", "")).strip()
        self._password = (password if password is not None else os.getenv("OPENF1_PASSWORD", "")).strip()
        per_second, per_minute = SPONSOR_LIMITS if self.authenticated else ANONYMOUS_LIMITS
        self.limiter = RateLimiter(per_second * RATE_LIMIT_MARGIN, per_minute * RATE_LIMIT_MARGIN)
        self.verbose = verbose
        self._client = httpx.Client(timeout=REQUEST_TIMEOUT_S, follow_redirects=True)
        self._token = ""
        self._token_expires_at = 0.0

    @property
    def authenticated(self) -> bool:
        return bool(self._username and self._password)

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> "OpenF1Client":
        return self

    def __exit__(self, *_exc) -> None:
        self.close()

    # ---------- authentication ----------

    def _fetch_token(self) -> None:
        """Exchange username and password for a bearer token. Never logs either value."""
        self.limiter.acquire()
        try:
            response = self._client.post(
                TOKEN_URL,
                data={"username": self._username, "password": self._password},
                headers={"Content-Type": "application/x-www-form-urlencoded"},
            )
        except httpx.HTTPError as exc:
            raise OpenF1Error(f"could not reach the token endpoint: {type(exc).__name__}") from exc
        if response.status_code != 200:
            # The body may echo the submitted form, so only the status code is reported.
            #
            # The status decides what to blame. 401/403 really is the credentials; 5xx is OpenF1
            # being down and has nothing to do with them. Saying "check OPENF1_USERNAME /
            # OPENF1_PASSWORD" on a 502 sends whoever is on call to re-issue a working password
            # during an outage - seen on 2026-10-31, when every endpoint failed this way and the
            # credentials were fine.
            blame = (
                "check OPENF1_USERNAME / OPENF1_PASSWORD"
                if response.status_code in (400, 401, 403)
                else "this is an OpenF1 server error, not a credential problem; it should clear on its own"
                if response.status_code >= 500
                else "unexpected response from the token endpoint"
            )
            raise OpenF1Error(
                f"token request failed with HTTP {response.status_code}; {blame}"
            )
        payload = response.json()
        self._token = payload.get("access_token", "")
        if not self._token:
            raise OpenF1Error("token response contained no access_token")
        self._token_expires_at = time.monotonic() + float(payload.get("expires_in", 3600))
        if self.verbose:
            print(f"  [openf1] token acquired, valid for {int(float(payload.get('expires_in', 3600)))}s", flush=True)

    def _auth_header(self) -> dict[str, str]:
        if not self.authenticated:
            return {}
        if not self._token or time.monotonic() > self._token_expires_at - TOKEN_REFRESH_MARGIN_S:
            self._fetch_token()
        return {"Authorization": f"Bearer {self._token}"}

    # ---------- requests ----------

    def get(self, endpoint: str, allow_missing: bool = False, filters: list[str] | None = None, **params) -> list[dict]:
        """GET one OpenF1 endpoint and return the decoded rows.

        Some sessions simply have no weather or race control data, and OpenF1 answers those with
        404 rather than an empty list. `allow_missing` turns that into [] so one absent optional
        table does not cost the whole race, while a mistyped endpoint still raises.

        `filters` carries OpenF1's comparison filters as whole literal strings, for example
        `["date_start>=2025-05-25T13:30:00"]`. They cannot go through `params`: OpenF1 expects the
        operator unescaped in the query, and httpx percent-encodes both it and the `=` that
        follows, which the API answers with a 404 "No results found". So they are appended to the
        URL by hand and `params` is left to carry plain equality. Note that the field is not
        always `date`: `laps` timestamps its rows with `date_start`, and `stints` and `drivers`
        carry no timestamp at all.
        """
        url = f"{API_URL}/{endpoint.lstrip('/')}"
        clean: dict | None = {k: v for k, v in params.items() if v is not None}
        if filters:
            query = urlencode(clean or {})
            url = f"{url}?{query}&{'&'.join(filters)}" if query else f"{url}?{'&'.join(filters)}"
            # None, not {}: httpx replaces the URL's query with whatever `params` holds, so an
            # empty dict would discard the query just built and fetch every session at once.
            clean = None
        last_error = ""
        for attempt in range(1, MAX_ATTEMPTS + 1):
            headers = {"accept": "application/json", **self._auth_header()}
            self.limiter.acquire()
            try:
                response = self._client.get(url, params=clean, headers=headers)
            except httpx.HTTPError as exc:
                last_error = f"{type(exc).__name__}"
                self._sleep_before_retry(attempt, endpoint, last_error)
                continue
            if response.status_code == 200:
                rows = response.json()
                return rows if isinstance(rows, list) else [rows]
            if response.status_code == 404 and allow_missing:
                return []
            if response.status_code == 401 and self.authenticated:
                # The token may have been revoked early; force one refresh before giving up.
                self._token, self._token_expires_at = "", 0.0
                last_error = "HTTP 401"
                self._sleep_before_retry(attempt, endpoint, last_error)
                continue
            if response.status_code == 429 or response.status_code >= 500:
                last_error = f"HTTP {response.status_code}"
                self._sleep_before_retry(attempt, endpoint, last_error, response.headers.get("retry-after"))
                continue
            raise OpenF1Error(f"GET {endpoint} {clean} failed with HTTP {response.status_code}")
        raise OpenF1Error(f"GET {endpoint} {clean} failed after {MAX_ATTEMPTS} attempts ({last_error})")

    def _sleep_before_retry(self, attempt: int, endpoint: str, reason: str, retry_after: str | None = None) -> None:
        if attempt >= MAX_ATTEMPTS:
            return
        delay = BACKOFF_BASE_S * (2 ** (attempt - 1))
        if retry_after:
            try:
                delay = max(delay, float(retry_after))
            except ValueError:
                pass
        if self.verbose:
            print(f"  [openf1] {endpoint}: {reason}, retry {attempt} in {delay:.0f}s", flush=True)
        time.sleep(delay)

    # ---------- convenience ----------

    def sessions(self, **filters) -> list[dict]:
        return self.get("sessions", **filters)

    def session_key(
        self, year: int, country: str | None = None, circuit: str | None = None, session_name: str = "Race"
    ) -> int | None:
        """The session_key for one session, or None when OpenF1 does not have it."""
        rows = self.sessions(year=year, country_name=country, circuit_short_name=circuit, session_name=session_name)
        return int(rows[0]["session_key"]) if rows else None
