"""Abstention: decided in code, before the answer model is called.

The signal is the best retrieval score of the question's candidates. Which score that is
depends on the configuration:

    rerank on           -> the highest reranker score (a logit)
    dense or hybrid     -> the highest cosine similarity of the dense candidates
    keyword only        -> the highest ts_rank_cd score

A question is refused when there are no candidates or the signal is below the cut-off.
The cut-offs are chosen on the dev split (tune.py) and never on the test split.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise


def signal_name(search: str, rerank: bool) -> str:
    if rerank:
        return "rerank"
    if search in {"dense", "hybrid"}:
        return "dense"
    if search == "keyword":
        return "keyword"
    raise ValueError(f"unknown search mode: {search}")


@dataclass(frozen=True)
class AbstainDecision:
    abstain: bool
    signal: str
    score: float | None
    cutoff: float


def decide(signal: str, score: float | None, cutoff: float) -> AbstainDecision:
    """Refuse when nothing was retrieved or the best score is below the cut-off."""
    return AbstainDecision(abstain=score is None or score < cutoff, signal=signal, score=score, cutoff=cutoff)


def choose_cutoff(answerable: Sequence[float | None], unanswerable: Sequence[float | None]) -> tuple[float, float]:
    """The cut-off that best separates the two groups on the dev split.

    Maximises (share of unanswerable refused) + (share of answerable kept), which is
    Youden's J plus one. Candidate cut-offs lie midway between neighbouring observed
    scores. Ties go to the lower cut-off, the one that refuses less. A question with no
    candidates (None) is refused at every cut-off.

    Returns (cutoff, objective).
    """
    if not answerable or not unanswerable:
        raise ValueError("both groups are needed to choose a cut-off")
    observed = sorted({s for s in [*answerable, *unanswerable] if s is not None})
    if not observed:
        raise ValueError("no scores to choose a cut-off from")
    candidates = [observed[0] - 1.0] + [(a + b) / 2.0 for a, b in pairwise(observed)]
    best_cutoff = candidates[0]
    best_value = -1.0
    for cutoff in candidates:
        refused = sum(1 for s in unanswerable if s is None or s < cutoff) / len(unanswerable)
        kept = sum(1 for s in answerable if s is not None and s >= cutoff) / len(answerable)
        if refused + kept > best_value + 1e-12:
            best_value = refused + kept
            best_cutoff = cutoff
    return best_cutoff, best_value
