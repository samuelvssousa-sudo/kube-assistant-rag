"""The search: one question → the best chunks and the coverage signal (architecture §3, step 4).

A pure function of the question, the index and the settings. It doesn't rewrite the question, call
the LLM, or know about versions, rules or memory.
"""

from __future__ import annotations

import numpy as np

from kube_assistant.retrieval.bm25 import Bm25
from kube_assistant.retrieval.embedder import Embedder
from kube_assistant.retrieval.fusion import order, ranks, reciprocal_rank_fusion, weighted_sum
from kube_assistant.retrieval.identifiers import IdentifierIndex
from kube_assistant.retrieval.index import SearchIndex
from kube_assistant.retrieval.settings import CoverageSettings, RetrievalSettings
from kube_assistant.retrieval.tokenizer import tokenize
from kube_assistant.schemas.retrieval import Coverage, Evidence, RetrievalResult, RetrievedChunk


class Retriever:
    def __init__(self, index: SearchIndex, embedder: Embedder, settings: RetrievalSettings) -> None:
        self._index = index
        self._embedder = embedder
        self._settings = settings
        self._bm25 = Bm25(index.tokens, settings.bm25)
        self._identifiers = IdentifierIndex(chunk.text for chunk in index.chunks)
        # Equal scores are ordered by chunk_id: the same question always gives the same list.
        ids = np.array([chunk.chunk_id for chunk in index.chunks])
        self._tie_break = np.argsort(np.argsort(ids))

    def search(self, query: str, top_k: int | None = None) -> RetrievalResult:
        """The ``top_k`` best chunks (default: the configured one). ``query`` can't be blank."""
        if not query.strip():
            raise ValueError("the query is blank")
        top_k = self._settings.top_k if top_k is None else top_k
        if top_k < 1:
            raise ValueError("top_k must be at least 1")

        words = tokenize(query, self._settings.tokenizer)
        bm25 = self._bm25.scores(words)
        dense = self._dense_scores(query)
        bm25_ranks = ranks(bm25, self._tie_break, matched=bm25 > 0)
        dense_ranks = ranks(dense, self._tie_break)
        fused = self._fuse(bm25, dense, bm25_ranks, dense_ranks)

        best = [position for position in order(fused, self._tie_break)[:top_k] if fused[position] > 0]
        best_bm25 = float(bm25.max())
        # No words, as in "why?": nothing matched, and nothing to divide by.
        share = best_bm25 / self._bm25.highest_possible(words) if words else 0.0
        evidence = Evidence(
            identifiers=self._identifiers.found_in(query),
            best_bm25=best_bm25,
            best_bm25_share=share,
            best_dense=float(dense.max()),
        )
        return RetrievalResult(
            query=query,
            coverage_code=coverage_code(evidence, self._settings.coverage),
            evidence=evidence,
            chunks=tuple(
                RetrievedChunk(
                    chunk=self._index.chunks[position],
                    rank=rank,
                    score=float(fused[position]),
                    bm25_score=float(bm25[position]),
                    bm25_rank=int(bm25_ranks[position]) or None,
                    dense_score=float(dense[position]),
                    dense_rank=int(dense_ranks[position]) or None,
                )
                for rank, position in enumerate(best, start=1)
            ),
        )

    def _dense_scores(self, query: str) -> np.ndarray:
        vector = self._embedder.embed([self._settings.embedding.query_instruction + query])[0]
        return (self._index.embeddings @ vector).astype(np.float64)      # normalized: dot = cosine

    def _fuse(
        self, bm25: np.ndarray, dense: np.ndarray, bm25_ranks: np.ndarray, dense_ranks: np.ndarray
    ) -> np.ndarray:
        fusion = self._settings.fusion
        if fusion.method == "weighted":
            return weighted_sum(bm25, dense, dense_weight=fusion.dense_weight)
        rankings = {"rrf": (bm25_ranks, dense_ranks), "bm25": (bm25_ranks,), "dense": (dense_ranks,)}
        return reciprocal_rank_fusion(rankings[fusion.method], k=fusion.rrf_k, candidates=fusion.candidates)


def coverage_code(evidence: Evidence, settings: CoverageSettings) -> Coverage:
    """`none` only when nothing at all points to the base (D16).

    The two mistakes don't cost the same. After a wrong `some`, the LLM can still say that the
    passages don't answer. After a wrong `none`, it never sees them.
    """
    found = (
        evidence.identifiers
        or evidence.best_bm25 >= settings.min_bm25
        or evidence.best_bm25_share >= settings.min_bm25_share
        or evidence.best_dense >= settings.min_dense
    )
    return "some" if found else "none"
