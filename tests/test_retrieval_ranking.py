"""Tokenizer (D14), BM25 and fusion (D15), on lists small enough to check by hand."""

import math

import numpy as np
import pytest

from kube_assistant.retrieval.bm25 import Bm25
from kube_assistant.retrieval.fusion import order, ranks, reciprocal_rank_fusion, weighted_sum
from kube_assistant.retrieval.identifiers import identifiers
from kube_assistant.retrieval.settings import Bm25Settings, TokenizerSettings
from kube_assistant.retrieval.tokenizer import tokenize


@pytest.mark.parametrize(
    ("compounds", "text", "expected"),
    [
        ("keep", "CrashLoopBackOff", ["crashloopbackoff"]),
        ("keep", "kubectl delete pod web --grace-period=0", ["kubectl", "delete", "pod", "web", "grace-period", "0"]),
        ("keep", "`spec.containers[].resources`.", ["spec.containers", "resources"]),
        ("keep", "Exit Code:    137", ["exit", "code", "137"]),
        ("split", "--grace-period targetPort", ["grace", "period", "targetport"]),
        ("both", "grace-period", ["grace-period", "grace", "period"]),
        ("both", "targetPort", ["targetport", "target", "port"]),
        ("both", "OOMKilled", ["oomkilled", "oom", "killed"]),
        ("both", "CrashLoopBackOff", ["crashloopbackoff", "crash", "loop", "back", "off"]),
        ("both", "pod pod", ["pod", "pod"]),                # repeated words count
        ("keep", " \n--- ", []),
    ],
)
def test_tokens_of_kubernetes_terms(compounds: str, text: str, expected: list[str]) -> None:
    assert tokenize(text, TokenizerSettings(compounds=compounds, stopwords=False)) == expected


def test_stopwords_are_dropped_but_not_the_words_that_change_the_meaning() -> None:
    settings = TokenizerSettings(compounds="keep", stopwords=True)
    assert tokenize("Why is my pod not up?", settings) == ["pod", "not", "up"]


def test_identifiers_are_joined_names_and_nothing_else() -> None:
    text = "targetPort, `OOMKilled` and spec.hostIP; not Pod, URLs, 128MiB, MiB, grace-period or 2024T10Z"
    assert identifiers(text) == {"targetPort", "OOMKilled", "hostIP"}


def test_bm25_score_by_hand() -> None:
    bm25 = Bm25([["pod", "crash"], ["pod", "pod"], ["image"]], Bm25Settings(k1=1.5, b=0.75))
    # "crash": 1 of 3 documents. Document 0 has 2 words, the average is 5/3.
    idf = math.log(1 + (3 - 1 + 0.5) / (1 + 0.5))
    penalty = 1.5 * (1 - 0.75 + 0.75 * 2 / (5 / 3))
    assert bm25.scores(["crash"]) == pytest.approx([idf * 2.5 / (1 + penalty), 0, 0])


def test_bm25_never_goes_negative_for_a_word_in_every_document() -> None:
    scores = Bm25([["pod"], ["pod"], ["pod", "x"]], Bm25Settings(k1=1.5, b=0.75)).scores(["pod"])
    assert (scores > 0).all()


def test_the_highest_possible_score_counts_unknown_words() -> None:
    bm25 = Bm25([["pod"], ["pod"]], Bm25Settings(k1=1.5, b=0.75))
    assert bm25.highest_possible(["pod"]) == pytest.approx(2.5 * math.log(1 + 0.5 / 2.5))
    assert bm25.highest_possible(["istio"]) == pytest.approx(2.5 * math.log(1 + 2.5 / 0.5))


def test_bm25_of_unknown_words_is_zero() -> None:
    assert not Bm25([["pod"]], Bm25Settings(k1=1.5, b=0.75)).scores(["istio"]).any()


TIE_BREAK = np.array([2, 0, 1])


def test_equal_scores_follow_the_tie_break() -> None:
    assert order(np.array([1.0, 1.0, 1.0]), TIE_BREAK).tolist() == [1, 2, 0]
    assert order(np.array([0.0, 1.0, 2.0]), TIE_BREAK).tolist() == [2, 1, 0]


def test_unmatched_documents_have_no_rank() -> None:
    scores = np.array([0.0, 3.0, 5.0])
    assert ranks(scores, TIE_BREAK, matched=scores > 0).tolist() == [0, 2, 1]


def test_rrf_by_hand() -> None:
    fused = reciprocal_rank_fusion([np.array([1, 2, 0]), np.array([3, 1, 2])], k=60, candidates=2)
    # Document 0: 1st, then 3rd (below `candidates`). Document 1: 2nd and 1st. Document 2: only 2nd.
    assert fused == pytest.approx([1 / 61, 1 / 62 + 1 / 61, 1 / 62])


def test_weighted_sum_by_hand() -> None:
    fused = weighted_sum(np.array([0.0, 10.0, 5.0]), np.array([0.8, 0.6, 0.7]), dense_weight=0.7)
    assert fused == pytest.approx([0.7, 0.3, 0.5])


def test_weighted_sum_with_no_lexical_match_is_the_dense_order() -> None:
    assert weighted_sum(np.zeros(2), np.array([0.2, 0.9]), dense_weight=0.5) == pytest.approx([0.0, 0.5])
