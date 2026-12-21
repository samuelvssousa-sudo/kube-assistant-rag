"""The redaction over the documentation: every candidate explained, and the report up to date."""

import pytest

from kube_assistant.evals import secrets_report
from kube_assistant.rules.secrets import load_secret_patterns


@pytest.fixture(scope="module")
def found():
    chunks = secrets_report.load_chunks()
    return len(chunks), secrets_report.candidates(chunks, load_secret_patterns(secrets_report.CONFIG))


def test_every_candidate_in_the_documentation_is_explained(found) -> None:
    _, candidates = found
    reviewed = {(review.chunk_id, review.kind, review.outcome): review.count for review in secrets_report.load_reviews()}
    assert dict(candidates) == reviewed
