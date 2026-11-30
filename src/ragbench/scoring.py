"""Retrieval metrics and the statistics reported with them. Pure functions, no I/O.

Gold is a set of character spans in the parsed text (the evidence quotes). A retrieved
chunk is relevant to a quote when it comes from the same document and its span covers
the quote completely. That definition does not depend on how the text was chunked.
"""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass


@dataclass(frozen=True)
class Span:
    document: str
    start: int
    end: int


def covers(chunk: Span, quote: Span) -> bool:
    return chunk.document == quote.document and chunk.start <= quote.start and quote.end <= chunk.end


def first_full_rank(ranked: Sequence[Span], quotes: Sequence[Span], need_all: bool) -> int | None:
    """1-based rank at which the evidence is in hand, or None when it never is.

    need_all=False: the first chunk that covers any quote (quotes are alternatives).
    need_all=True:  the first rank by which every quote has been covered by some chunk
                    (multi-section questions: a hit needs all of them).
    """
    if not quotes:
        raise ValueError("a question without evidence has no rank")
    first: list[int | None] = []
    for quote in quotes:
        rank = next((i for i, chunk in enumerate(ranked, start=1) if covers(chunk, quote)), None)
        first.append(rank)
    if need_all:
        if any(rank is None for rank in first):
            return None
        return max(rank for rank in first if rank is not None)
    found = [rank for rank in first if rank is not None]
    return min(found) if found else None


def hit_at(rank: int | None, k: int) -> int:
    return 1 if rank is not None and rank <= k else 0


def reciprocal_rank(rank: int | None, cutoff: int = 10) -> float:
    return 1.0 / rank if rank is not None and rank <= cutoff else 0.0


def mean(values: Sequence[float]) -> float:
    if not values:
        raise ValueError("mean of nothing")
    return sum(values) / len(values)


def percentile(sorted_values: Sequence[float], q: float) -> float:
    """Linear interpolation between closest ranks, q in [0, 1]."""
    if not sorted_values:
        raise ValueError("percentile of nothing")
    position = q * (len(sorted_values) - 1)
    low = math.floor(position)
    high = math.ceil(position)
    if low == high:
        return sorted_values[low]
    return sorted_values[low] + (sorted_values[high] - sorted_values[low]) * (position - low)


def bootstrap_interval(
    values: Sequence[float], resamples: int = 10_000, seed: int = 20261130, level: float = 0.95
) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean of per-question values."""
    if not values:
        raise ValueError("bootstrap of nothing")
    rng = random.Random(seed)
    n = len(values)
    means = sorted(sum(values[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    tail = (1.0 - level) / 2.0
    return percentile(means, tail), percentile(means, 1.0 - tail)


def paired_bootstrap_interval(
    a: Sequence[float], b: Sequence[float], resamples: int = 10_000, seed: int = 20261130, level: float = 0.95
) -> tuple[float, float]:
    """Interval for mean(b) - mean(a), resampling questions so each pair stays together."""
    if len(a) != len(b):
        raise ValueError("paired samples must have the same length")
    return bootstrap_interval([y - x for x, y in zip(a, b, strict=True)], resamples, seed, level)


def mcnemar_exact(a: Sequence[int], b: Sequence[int]) -> tuple[int, int, float]:
    """Exact two-sided McNemar test on paired 0/1 outcomes.

    Returns (questions only a got, questions only b got, p-value). The p-value is the
    two-sided binomial probability of a split at least this uneven among the discordant
    pairs when each side is equally likely. With no discordant pairs it is 1.0.
    """
    if len(a) != len(b):
        raise ValueError("paired samples must have the same length")
    only_a = sum(1 for x, y in zip(a, b, strict=True) if x and not y)
    only_b = sum(1 for x, y in zip(a, b, strict=True) if y and not x)
    n = only_a + only_b
    if n == 0:
        return 0, 0, 1.0
    smaller = min(only_a, only_b)
    tail = sum(math.comb(n, i) for i in range(smaller + 1)) / 2**n
    return only_a, only_b, min(1.0, 2.0 * tail)
