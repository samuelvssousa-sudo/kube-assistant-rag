"""Network side of the snapshot: bounded retries on transient errors, never on a missing file."""

import io
import urllib.error

import pytest

from kube_assistant.ingestion import github

COMMIT = "674d4748c5431a8aceea30e883d35d1c4b1dba48"


class _Response(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


@pytest.fixture
def no_sleep(monkeypatch: pytest.MonkeyPatch) -> list[float]:
    waits: list[float] = []
    monkeypatch.setattr(github.time, "sleep", waits.append)
    return waits


def _urlopen_sequence(monkeypatch: pytest.MonkeyPatch, outcomes: list) -> list[str]:
    """Each call to urlopen takes the next outcome: bytes to return, or an exception to raise."""
    urls: list[str] = []

    def urlopen(request, timeout):
        urls.append(request.full_url)
        outcome = outcomes.pop(0)
        if isinstance(outcome, Exception):
            raise outcome
        return _Response(outcome)

    monkeypatch.setattr(github.urllib.request, "urlopen", urlopen)
    return urls


def _http_error(code: int) -> urllib.error.HTTPError:
    return urllib.error.HTTPError("https://x", code, "error", {}, None)


def test_the_url_has_the_full_commit(monkeypatch: pytest.MonkeyPatch, no_sleep: list[float]) -> None:
    urls = _urlopen_sequence(monkeypatch, [b"data"])
    assert github.github_fetcher("kubernetes/website", COMMIT)("hugo.toml") == b"data"
    assert urls == [f"https://raw.githubusercontent.com/kubernetes/website/{COMMIT}/hugo.toml"]


def test_transient_errors_are_retried(monkeypatch: pytest.MonkeyPatch, no_sleep: list[float]) -> None:
    urls = _urlopen_sequence(monkeypatch, [TimeoutError("timed out"), _http_error(503), b"data"])
    assert github.github_fetcher("kubernetes/website", COMMIT)("hugo.toml") == b"data"
    assert len(urls) == 3
    assert no_sleep == [1.0, 2.0]          # backoff between attempts


def test_retries_are_bounded(monkeypatch: pytest.MonkeyPatch, no_sleep: list[float]) -> None:
    _urlopen_sequence(monkeypatch, [TimeoutError("timed out")] * github.ATTEMPTS)
    with pytest.raises(TimeoutError):
        github.github_fetcher("kubernetes/website", COMMIT)("hugo.toml")


def test_a_missing_file_is_not_retried(monkeypatch: pytest.MonkeyPatch, no_sleep: list[float]) -> None:
    urls = _urlopen_sequence(monkeypatch, [_http_error(404)])
    assert github.github_fetcher("kubernetes/website", COMMIT)("nope.md") is None
    assert len(urls) == 1


def test_other_client_errors_are_not_retried(monkeypatch: pytest.MonkeyPatch, no_sleep: list[float]) -> None:
    urls = _urlopen_sequence(monkeypatch, [_http_error(403)])
    with pytest.raises(urllib.error.HTTPError):
        github.github_fetcher("kubernetes/website", COMMIT)("hugo.toml")
    assert len(urls) == 1


def test_commit_date_checks_the_commit(monkeypatch: pytest.MonkeyPatch, no_sleep: list[float]) -> None:
    body = f'{{"sha": "{COMMIT}", "commit": {{"committer": {{"date": "2026-12-17T14:19:59Z"}}}}}}'
    _urlopen_sequence(monkeypatch, [body.encode()])
    assert github.github_commit_date("kubernetes/website", COMMIT) == "2026-12-17T14:19:59Z"
