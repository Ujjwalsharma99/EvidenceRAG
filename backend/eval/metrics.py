"""Retrieval and answer-quality metrics.

Relevance is judged at (document, page) level so labels survive re-chunking.
"""
from collections.abc import Iterable

Key = tuple[str, int]  # (doc_name, page)


def recall_at_k(retrieved: list[Key], relevant: set[Key], k: int) -> float:
    """Fraction of relevant (doc, page) pairs found in the top-k results."""
    if not relevant:
        return 0.0
    return len(set(retrieved[:k]) & relevant) / len(relevant)


def hit_at_k(retrieved: list[Key], relevant: set[Key], k: int) -> float:
    """1 if any relevant item is in the top-k, else 0."""
    return 1.0 if set(retrieved[:k]) & relevant else 0.0


def reciprocal_rank(retrieved: list[Key], relevant: set[Key]) -> float:
    """1 / rank of the first relevant result (0 if none)."""
    for rank, key in enumerate(retrieved, start=1):
        if key in relevant:
            return 1.0 / rank
    return 0.0


def mean(xs: Iterable[float]) -> float:
    xs = list(xs)
    return sum(xs) / len(xs) if xs else 0.0


def citation_metrics(answer_markers: list[int], n_sources: int, cited_keys: list[Key], relevant: set[Key]) -> dict:
    """
    validity  : share of [n] markers that point to a retrieved source
    precision : share of valid cited sources that are labelled relevant
    """
    total = len(answer_markers)
    valid = [m for m in answer_markers if 1 <= m <= n_sources]
    return {
        "citation_validity": len(valid) / total if total else 0.0,
        "citation_precision": (sum(1 for k in cited_keys if k in relevant) / len(cited_keys)) if cited_keys else 0.0,
    }
