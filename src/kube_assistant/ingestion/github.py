"""The network side of the snapshot: raw files and the commit date, from GitHub.

Kept apart so everything else is tested offline. Only public, unauthenticated endpoints are used,
with a generic client name and no user data.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable

from kube_assistant.ingestion.snapshot import RAW_URL

COMMIT_API = "https://api.github.com/repos/{repository}/commits/{commit}"
TIMEOUT_SECONDS = 30
ATTEMPTS = 3                 # per file; the snapshot is still all or nothing
BACKOFF_SECONDS = 1.0        # doubled after each failed attempt
_HEADERS = {"User-Agent": "kube-assistant-rag-ingestion"}


def _is_transient(error: Exception) -> bool:
    """Worth another attempt: a server error or a network problem. A 4xx answer is final."""
    if isinstance(error, urllib.error.HTTPError):
        return error.code >= 500
    return isinstance(error, OSError)        # URLError, TimeoutError, ConnectionError


def _get(url: str) -> bytes:
    """GET with bounded retries on transient errors. The last error propagates."""
    request = urllib.request.Request(url, headers=_HEADERS)
    for attempt in range(1, ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
                return response.read()
        except Exception as error:  # noqa: BLE001 - classified right below
            if attempt == ATTEMPTS or not _is_transient(error):
                raise
            time.sleep(BACKOFF_SECONDS * 2 ** (attempt - 1))
    raise AssertionError("unreachable")


def github_fetcher(repository: str, commit: str) -> Callable[[str], bytes | None]:
    """fetch(path) → the file's bytes at ``commit``, or None on 404. Any other error propagates."""

    def fetch(path: str) -> bytes | None:
        try:
            return _get(RAW_URL.format(repository=repository, commit=commit, path=path))
        except urllib.error.HTTPError as error:
            if error.code == 404:
                return None
            raise

    return fetch


def github_commit_date(repository: str, commit: str) -> str:
    """The committer date of ``commit`` (ISO 8601, UTC). Also proves the commit exists."""
    data = json.loads(_get(COMMIT_API.format(repository=repository, commit=commit)))
    if data.get("sha") != commit:
        raise ValueError(f"GitHub answered for {data.get('sha')!r}, not {commit}")
    return data["commit"]["committer"]["date"]
