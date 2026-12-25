"""Ranking metrics that treat tied scores fairly.

A keyword baseline gives many candidates the same score. If ties were broken by row order, the
result would depend on luck, so both metrics return the average over every order of tied items.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from sklearn.metrics import ndcg_score

RELEVANT_LABEL = 2  # labels 2 (strong match) and 3 (ideal shortlist) count as relevant


def _expected_hits_at_k(hits: np.ndarray, scores: np.ndarray, k: int) -> float:
    """Expected number of hits in the top k when tied items are ordered at random."""
    total, slots = 0.0, k
    for value in np.unique(scores)[::-1]:  # highest score first
        group = hits[scores == value]
        taken = min(slots, len(group))
        total += group.mean() * taken
        slots -= taken
        if slots == 0:
            break
    return total


def precision_at_k(labels: Sequence[int], scores: Sequence[float], k: int = 5) -> float:
    """Share of the top k that is relevant (label >= 2)."""
    hits = np.asarray(labels) >= RELEVANT_LABEL
    return _expected_hits_at_k(hits.astype(float), np.asarray(scores, dtype=float), k) / k


def ndcg_at_k(labels: Sequence[int], scores: Sequence[float], k: int = 10) -> float:
    """NDCG@k with graded gain 2^label - 1. scikit-learn averages over tied scores."""
    gains = 2.0 ** np.asarray(labels) - 1.0
    return float(ndcg_score([gains], [np.asarray(scores, dtype=float)], k=k))


def hits_in_top_k(flags: Sequence[bool], scores: Sequence[float], k: int = 3) -> float:
    """Expected number of flagged items (for example hard negatives) in the top k."""
    return _expected_hits_at_k(np.asarray(flags, dtype=float), np.asarray(scores, dtype=float), k)
