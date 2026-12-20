"""Metrics of the retrieval alone, without the LLM (docs/03-evaluation.md, metrics 6, 7 and 8)."""

from __future__ import annotations

import time
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from kube_assistant.evals.retrieval_cases import RetrievalCase, chunk_labels
from kube_assistant.retrieval.identifiers import identifiers
from kube_assistant.retrieval.search import Retriever, coverage_code
from kube_assistant.retrieval.settings import CoverageSettings
from kube_assistant.schemas.chunk import Chunk
from kube_assistant.schemas.retrieval import RetrievalResult

RECALL_AT = 5
MRR_AT = 10
MAX_LATENCY_P95_MS = 100        # acceptance criterion of the retrieval
# Steps in which the thresholds are tried: 61 questions can't support more digits.
BM25_STEP = 0.5
COSINE_STEP = 0.01


@dataclass(frozen=True)
class Outcome:
    """What the search did with one case."""

    case: RetrievalCase
    result: RetrievalResult             # the first MRR_AT chunks

    @property
    def section_rank(self) -> int | None:
        """Rank of the first chunk that covers a relevant section (the hit rule of §3)."""
        relevant = set(self.case.relevant)
        return next((hit.rank for hit in self.result.chunks if chunk_labels(hit.chunk) & relevant), None)

    @property
    def page_rank(self) -> int | None:
        pages = {label.partition("#")[0] for label in self.case.relevant}
        return next((hit.rank for hit in self.result.chunks if hit.chunk.page_slug in pages), None)

    @property
    def is_hit(self) -> bool:
        return _within(self.section_rank, RECALL_AT)


@dataclass(frozen=True)
class RankingMetrics:
    """Over in-KB cases only: an out-of-KB question has nothing to find."""

    cases: int
    hits: int
    recall: float
    page_recall: float
    mrr: float


@dataclass(frozen=True)
class CoverageMetrics:
    in_kb: int
    false_none: int                     # in the KB, but the search said `none` (metric 8)
    out_of_kb: int
    true_none: int                      # out of the KB, and the search said `none` (metric 7)

    @property
    def false_none_rate(self) -> float:
        return _ratio(self.false_none, self.in_kb)

    @property
    def none_recall(self) -> float:
        return _ratio(self.true_none, self.out_of_kb)

    @property
    def none_precision(self) -> float:
        return _ratio(self.true_none, self.true_none + self.false_none)


def run_cases(retriever: Retriever, cases: Iterable[RetrievalCase]) -> list[Outcome]:
    return [Outcome(case, retriever.search(case.question, top_k=MRR_AT)) for case in cases]


def ranking_metrics(outcomes: Iterable[Outcome]) -> RankingMetrics:
    in_kb = [outcome for outcome in outcomes if outcome.case.in_kb]
    hits = sum(outcome.is_hit for outcome in in_kb)
    return RankingMetrics(
        cases=len(in_kb),
        hits=hits,
        recall=_ratio(hits, len(in_kb)),
        page_recall=_ratio(sum(_within(outcome.page_rank, RECALL_AT) for outcome in in_kb), len(in_kb)),
        mrr=_ratio(sum(1 / rank for outcome in in_kb if (rank := outcome.section_rank)), len(in_kb)),
    )


def coverage_metrics(outcomes: Iterable[Outcome], settings: CoverageSettings) -> CoverageMetrics:
    """Recomputed from the best scores, so any thresholds can be tried without searching again."""
    said_none = [
        (outcome.case.in_kb, coverage_code(outcome.result.evidence, settings) == "none") for outcome in outcomes
    ]
    return CoverageMetrics(
        in_kb=sum(in_kb for in_kb, _ in said_none),
        false_none=sum(in_kb and none for in_kb, none in said_none),
        out_of_kb=sum(not in_kb for in_kb, _ in said_none),
        true_none=sum(not in_kb and none for in_kb, none in said_none),
    )


def tune_coverage(outcomes: Sequence[Outcome], current: CoverageSettings) -> CoverageSettings:
    """First, no in-KB question blocked; then, as many out-of-KB questions caught as possible.

    A wrong `none` is final, a wrong `some` is not (see ``coverage_code``), and metric 8 is measured
    on the whole system: what the retrieval spends of its 10% is added to what the LLM spends.
    "No question blocked" must also hold one step above the chosen thresholds, so they never sit
    right under an in-KB question. Ties go to the lower thresholds, which block less.
    ``min_bm25_share`` keeps its ``current`` value.
    """
    if any(outcome.case.split != "dev" for outcome in outcomes):
        raise ValueError("thresholds are tuned on the dev split only (evaluation §2.4)")
    # The other evidence doesn't depend on these thresholds: what it covers can't be blocked.
    highest = current.model_copy(update={"min_bm25": float("inf"), "min_dense": float("inf")})
    open_cases = [outcome for outcome in outcomes if coverage_code(outcome.result.evidence, highest) == "none"]
    bm25 = np.array([outcome.result.evidence.best_bm25 for outcome in open_cases])
    dense = np.array([outcome.result.evidence.best_dense for outcome in open_cases])
    in_kb = np.array([outcome.case.in_kb for outcome in open_cases], dtype=bool)

    bm25_grid = np.arange(0, bm25.max(initial=0) + 3 * BM25_STEP, BM25_STEP)
    dense_grid = np.arange(0, round(1 / COSINE_STEP) + 1) * COSINE_STEP

    def blocked(group: np.ndarray) -> np.ndarray:
        """How many cases of the group each (BM25, cosine) pair of thresholds blocks."""
        below_bm25 = (bm25[group, None] < bm25_grid).astype(int)
        return below_bm25.T @ (dense[group, None] < dense_grid).astype(int)

    safe = blocked(in_kb)[1:, 1:] == 0                          # one step above, in both
    caught = np.where(safe, blocked(~in_kb)[:-1, :-1], -1)
    best = np.argwhere(caught == caught.max())
    row, column = min(best.tolist(), key=lambda cell: (cell[1], cell[0]))
    return current.model_copy(
        update={"min_bm25": round(float(bm25_grid[row]), 3), "min_dense": round(float(dense_grid[column]), 3)}
    )


def leave_one_out(outcomes: Sequence[Outcome], current: CoverageSettings) -> CoverageMetrics:
    """Each question judged by thresholds tuned without it: what to expect from new questions."""
    parts = [
        coverage_metrics([outcome], tune_coverage([other for other in outcomes if other is not outcome], current))
        for outcome in outcomes
    ]
    return CoverageMetrics(
        in_kb=sum(part.in_kb for part in parts),
        false_none=sum(part.false_none for part in parts),
        out_of_kb=sum(part.out_of_kb for part in parts),
        true_none=sum(part.true_none for part in parts),
    )


# --- rare identifiers --------------------------------------------------------------------------

_IDENTIFIER_QUESTION = "how do I set {} on my pod?"
_RARE_IN_CHUNKS = 2


def identifier_counts(chunks: Iterable[Chunk]) -> Counter[str]:
    """In how many chunks each identifier of the base is written."""
    return Counter(name for chunk in chunks for name in identifiers(chunk.text))


def rare_identifiers(chunks: Iterable[Chunk]) -> list[str]:
    """Identifiers written in one or two chunks of the whole base."""
    return sorted(name for name, count in identifier_counts(chunks).items() if count <= _RARE_IN_CHUNKS)


def identifier_recall(retriever: Retriever, names: Sequence[str]) -> float:
    """How often a question that names a rare identifier finds a chunk where it is written.

    A probe, not a quality metric: it is generated, needs no labels, and favors exact matching. It
    measures the one thing the golden set has few cases of, and the reason to have BM25 at all.
    """
    found = sum(
        any(
            name in identifiers(hit.chunk.text)
            for hit in retriever.search(_IDENTIFIER_QUESTION.format(name), top_k=RECALL_AT).chunks
        )
        for name in names
    )
    return _ratio(found, len(names))


def search_latencies(retriever: Retriever, cases: Sequence[RetrievalCase]) -> list[float]:
    """Milliseconds of each search, with the index and the model loaded."""
    retriever.search(cases[0].question)                 # the first search warms the model up
    latencies = []
    for case in cases:
        start = time.perf_counter()
        retriever.search(case.question)
        latencies.append(1000 * (time.perf_counter() - start))
    return latencies


def percentile_95(values: Sequence[float]) -> float:
    return float(np.percentile(values, 95))


def _within(rank: int | None, limit: int) -> bool:
    return rank is not None and rank <= limit


def _ratio(part: float, whole: int) -> float:
    return part / whole if whole else 0.0
