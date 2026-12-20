"""Acceptance with the real model and index: `python -m kube_assistant.retrieval index`, then
`pytest -m slow`. None of these questions comes from the golden set."""

import pytest

from kube_assistant.retrieval import cli
from kube_assistant.retrieval.embedder import FastEmbedEmbedder
from kube_assistant.retrieval.index import open_index
from kube_assistant.retrieval.search import Retriever
from kube_assistant.retrieval.settings import load_retrieval_settings

pytestmark = pytest.mark.slow


@pytest.fixture(scope="module")
def retriever() -> Retriever:
    root = cli.REPO_ROOT
    settings = load_retrieval_settings(root / cli.SETTINGS_PATH)
    index = open_index(root / cli.CHUNKS_PATH, root / cli.INDEX_DIR, settings)
    return Retriever(index, FastEmbedEmbedder(settings.embedding, allow_download=False), settings)


@pytest.mark.parametrize("word", ["CrashLoopBackOff", "OOMKilled", "ImagePullBackOff", "targetPort", "sidecar"])
def test_one_exact_word_has_coverage(retriever: Retriever, word: str) -> None:
    assert retriever.search(word).coverage_code == "some"


@pytest.mark.parametrize(
    ("question", "section"),
    [
        ("CrashLoopBackOff", "pod-lifecycle#container-restarts"),
        ("OOMKilled", "assign-memory-resource#exceed-a-container-s-memory-limit"),
        ("ImagePullBackOff", "images#imagepullbackoff"),
        ("targetPort", "service#field-spec-ports"),
        ("the container was killed because it ran out of ram", "assign-memory-resource#exceed-a-container-s-memory-limit"),
        ("give a slow app time to boot before checking it", "configure-liveness-readiness-startup-probes#define-startup-probes"),
    ],
)
def test_exact_words_and_paraphrases_reach_the_right_section(retriever: Retriever, question: str, section: str) -> None:
    page, anchor = section.split("#")
    result = retriever.search(question)
    assert any(hit.chunk.page_slug == page and anchor in hit.chunk.section_anchors for hit in result.chunks)


def test_the_real_search_is_deterministic(retriever: Retriever) -> None:
    assert retriever.search("why is my pod pending") == retriever.search("why is my pod pending")


def test_a_question_about_something_else_has_no_coverage(retriever: Retriever) -> None:
    assert retriever.search("best pasta recipe for dinner").coverage_code == "none"
