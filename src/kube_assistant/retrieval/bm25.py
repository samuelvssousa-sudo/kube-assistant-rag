"""BM25 over tokenized chunks.

Written here instead of using `rank-bm25`: its Okapi variant gives a negative or patched IDF to
words that are in most documents ("pod" is in most chunks), while the coverage threshold (D16)
needs scores that only grow with the evidence. This is the formula Lucene uses, whose IDF is
always positive.
"""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Sequence

import numpy as np

from kube_assistant.retrieval.settings import Bm25Settings


class Bm25:
    """The weight of every (word, document) pair is computed once; a search only adds them up."""

    def __init__(self, documents: Sequence[Sequence[str]], settings: Bm25Settings) -> None:
        self._size = len(documents)
        lengths = np.array([len(document) for document in documents], dtype=np.float64)
        average = lengths.mean() if lengths.any() else 1.0
        length_penalty = settings.k1 * (1 - settings.b + settings.b * lengths / average)

        postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for index, document in enumerate(documents):
            for word, count in Counter(document).items():
                postings[word].append((index, count))

        self._saturation = settings.k1 + 1
        self._weights: dict[str, tuple[np.ndarray, np.ndarray]] = {}
        for word, entries in postings.items():
            indices = np.array([index for index, _ in entries])
            counts = np.array([count for _, count in entries], dtype=np.float64)
            weights = self._idf(len(entries)) * counts * self._saturation / (counts + length_penalty[indices])
            self._weights[word] = (indices, weights)

    def scores(self, query: Sequence[str]) -> np.ndarray:
        """One score per document; 0 when it shares no word with the query."""
        scores = np.zeros(self._size)
        for word in query:
            if word in self._weights:
                indices, weights = self._weights[word]
                scores[indices] += weights
        return scores

    def highest_possible(self, query: Sequence[str]) -> float:
        """The limit of the score of this query: every word present and repeated without end.

        A word that no document has counts as the rarest one, so a question about something else
        stays far from its limit.
        """
        return sum(self._saturation * self._idf(self._documents_with(word)) for word in query)

    def _documents_with(self, word: str) -> int:
        return len(self._weights[word][0]) if word in self._weights else 0

    def _idf(self, documents: int) -> float:
        return math.log(1 + (self._size - documents + 0.5) / (documents + 0.5))
