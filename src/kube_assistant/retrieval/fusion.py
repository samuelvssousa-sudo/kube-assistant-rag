"""Ranking, and fusion of the two rankings into one order (decision D15). Pure functions.

Documents are positions in an array. A rank of 0 means "not in this list".
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np


def order(scores: np.ndarray, tie_break: np.ndarray) -> np.ndarray:
    """Positions from best to worst score; equal scores follow ``tie_break`` (ascending)."""
    return np.lexsort((tie_break, -scores))


def ranks(scores: np.ndarray, tie_break: np.ndarray, *, matched: np.ndarray | None = None) -> np.ndarray:
    """Rank (from 1) of each document; 0 where ``matched`` is false."""
    result = np.empty(len(scores), dtype=np.int64)
    result[order(scores, tie_break)] = np.arange(1, len(scores) + 1)
    # Unmatched documents score below every matched one, so dropping them leaves no gap.
    return result if matched is None else np.where(matched, result, 0)


def reciprocal_rank_fusion(rankings: Sequence[np.ndarray], *, k: int, candidates: int) -> np.ndarray:
    """Sum of 1 / (k + rank) over the lists, reading each down to ``candidates``."""
    total = np.zeros(len(rankings[0]))
    for ranking in rankings:
        listed = (ranking > 0) & (ranking <= candidates)
        total[listed] += 1.0 / (k + ranking[listed])
    return total


def weighted_sum(bm25: np.ndarray, dense: np.ndarray, *, dense_weight: float) -> np.ndarray:
    """Both scores scaled to 0..1 over this query's documents, then averaged by weight."""
    return dense_weight * _min_max(dense) + (1 - dense_weight) * _min_max(bm25)


def _min_max(scores: np.ndarray) -> np.ndarray:
    low, high = scores.min(), scores.max()
    return (scores - low) / (high - low) if high > low else np.zeros(len(scores))
