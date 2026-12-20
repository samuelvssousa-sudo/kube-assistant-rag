"""Metrics of the retrieval alone, without the LLM (docs/03-evaluation.md, metrics 6, 7 and 8)."""

from __future__ import annotations

import re
from collections import Counter
from collections.abc import Iterable, Sequence
from dataclasses import dataclass

import numpy as np

from kube_assistant.evals.retrieval_cases import RetrievalCase, chunk_labels
from kube_assistant.retrieval.search import Retriever, coverage_code
from kube_assistant.retrieval.settings import CoverageSettings
from kube_assistant.schemas.chunk import Chunk
from kube_assistant.schemas.retrieval import RetrievalResult

RECALL_AT = 5
MRR_AT = 10
MAX_FALSE_NONE = 0.10           # metric 8: at most 10% of the in-KB questions may be blocked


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
        (case.in_kb, coverage_code(found.best_bm25, found.best_bm25_share, found.best_dense, settings) == "none")
        for case, found in ((outcome.case, outcome.result) for outcome in outcomes)
    ]
    return CoverageMetrics(
        in_kb=sum(in_kb for in_kb, _ in said_none),
        false_none=sum(in_kb and none for in_kb, none in said_none),
        out_of_kb=sum(not in_kb for in_kb, _ in said_none),
        true_none=sum(not in_kb and none for in_kb, none in said_none),
    )


def tune_coverage(outcomes: Sequence[Outcome], current: CoverageSettings) -> CoverageSettings:
    """The thresholds that catch the most out-of-KB questions within the limit of metric 8.

    Candidates are the midpoints between neighbouring scores, so a threshold never sits exactly on
    a case. Ties go to fewer blocked in-KB questions, then to the lower thresholds (they abstain
    less). ``min_bm25_share`` keeps its ``current`` value: dev has no one-word question to tune it on.
    """
    if any(outcome.case.split != "dev" for outcome in outcomes):
        raise ValueError("thresholds are tuned on the dev split only (evaluation §2.4)")
    candidates = [
        current.model_copy(update={"min_bm25": bm25, "min_dense": dense})
        for bm25 in _midpoints(outcome.result.best_bm25 for outcome in outcomes)
        for dense in _midpoints(outcome.result.best_dense for outcome in outcomes)
    ]

    def preference(settings: CoverageSettings) -> tuple[float, ...]:
        metrics = coverage_metrics(outcomes, settings)
        return (metrics.true_none, -metrics.false_none, -settings.min_dense, -settings.min_bm25)

    allowed = [c for c in candidates if coverage_metrics(outcomes, c).false_none_rate <= MAX_FALSE_NONE]
    return max(allowed, key=preference)


def _midpoints(scores: Iterable[float]) -> list[float]:
    """0 (never `none`), then the middle of each gap, rounded as they are written in the config."""
    ordered = sorted(set(scores))
    return sorted({0.0, *(round((low + high) / 2, 3) for low, high in zip(ordered, ordered[1:], strict=False))})


# --- rare identifiers --------------------------------------------------------------------------

# Field and reason names, as Kubernetes writes them: `targetPort`, `ImagePullBackOff`.
_IDENTIFIER = re.compile(r"\b(?:[a-z]+(?:[A-Z][a-z0-9]*)+|(?:[A-Z][a-z0-9]+){2,})\b")
_IDENTIFIER_QUESTION = "how do I set {} on my pod?"
_RARE_IN_CHUNKS = 2


def rare_identifiers(chunks: Iterable[Chunk]) -> list[str]:
    """Identifiers written in one or two chunks of the whole base."""
    counts = Counter(name for chunk in chunks for name in set(_IDENTIFIER.findall(chunk.text)))
    return sorted(name for name, count in counts.items() if count <= _RARE_IN_CHUNKS)


def identifier_recall(retriever: Retriever, identifiers: Sequence[str]) -> float:
    """How often a question that names a rare identifier finds a chunk where it is written.

    A probe, not a quality metric: it is generated, needs no labels, and favors exact matching. It
    measures the one thing the golden set has few cases of, and the reason to have BM25 at all.
    """
    found = sum(
        any(
            name in _IDENTIFIER.findall(hit.chunk.text)
            for hit in retriever.search(_IDENTIFIER_QUESTION.format(name), top_k=RECALL_AT).chunks
        )
        for name in identifiers
    )
    return _ratio(found, len(identifiers))


def percentile_95(values: Sequence[float]) -> float:
    return float(np.percentile(values, 95))


def _within(rank: int | None, limit: int) -> bool:
    return rank is not None and rank <= limit


def _ratio(part: float, whole: int) -> float:
    return part / whole if whole else 0.0
