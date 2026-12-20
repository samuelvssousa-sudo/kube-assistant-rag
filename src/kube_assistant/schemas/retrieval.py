"""What the retrieval returns: the ranked chunks, how each search scored them, and the coverage."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from kube_assistant.schemas.chunk import Chunk
from kube_assistant.strict_model import StrictModel

# `none`: no relevant passage, the abstention path (R3). Full or partial is the LLM's judgment.
Coverage = Literal["some", "none"]


class RetrievedChunk(StrictModel):
    """One result. A rank is the position in that search's own list; None: not in the list."""

    chunk: Chunk                    # id, url, section_anchors, feature_states, min_version, text
    rank: int = Field(ge=1)
    score: float                    # of the fusion; only comparable within one result
    bm25_score: float
    bm25_rank: int | None
    dense_score: float              # cosine similarity
    dense_rank: int | None


class Evidence(StrictModel):
    """What the coverage is decided on, over the whole base (D16)."""

    identifiers: tuple[str, ...]    # names such as `OOMKilled`, in the question and in the base
    best_bm25: float
    best_bm25_share: float          # best_bm25 / the highest score this question could have
    best_dense: float


class RetrievalResult(StrictModel):
    query: str
    coverage_code: Coverage
    evidence: Evidence
    chunks: tuple[RetrievedChunk, ...]
