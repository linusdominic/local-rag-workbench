"""Abstention: decided in code, before the answer model is called.

The signal is the best retrieval score of the question's candidates. Which score that is
depends on the configuration:

    rerank on           -> the highest reranker score (a logit)
    dense or hybrid     -> the highest cosine similarity of the dense candidates
    keyword only        -> the highest ts_rank_cd score

A question is refused when there are no candidates or the signal is below the cut-off.
The cut-offs are chosen on the dev split (tune.py) and never on the test split.

How a cut-off is chosen: the highest value that wrongly refuses at most 5% of the
answerable dev questions. A refusal of a question the system could have answered is the
costlier mistake here, because the answer model is a second line of defence for the
questions that get through.

The first rule tried was the balanced one, `balanced_cutoff`: maximise the share of
unanswerable questions refused plus the share of answerable questions kept. On the dev
split it set cut-offs that refused 24 of the 56 answerable questions with reranking on
page windows, in order to catch near-miss questions whose passages score as high as
those of answerable ones. It was replaced before the test split was run. Its dev numbers
are still reported next to the chosen ones in results/tuning.md.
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


def _candidates(answerable: Sequence[float | None], unanswerable: Sequence[float | None]) -> list[float]:
    """Cut-offs worth trying: one below every score, then the midpoints between neighbouring scores."""
    if not answerable or not unanswerable:
        raise ValueError("both groups are needed to choose a cut-off")
    observed = sorted({s for s in [*answerable, *unanswerable] if s is not None})
    if not observed:
        raise ValueError("no scores to choose a cut-off from")
    return [observed[0] - 1.0] + [(a + b) / 2.0 for a, b in pairwise(observed)]


def refused(scores: Sequence[float | None], cutoff: float) -> int:
    """How many of these questions the rule refuses at this cut-off. No candidates (None) is always a refusal."""
    return sum(1 for s in scores if s is None or s < cutoff)


MAX_WRONG_REFUSAL_SHARE = 0.05


def choose_cutoff(
    answerable: Sequence[float | None],
    unanswerable: Sequence[float | None],
    max_wrong_refusal_share: float = MAX_WRONG_REFUSAL_SHARE,
) -> float:
    """The cut-off that refuses the most unanswerable questions while wrongly refusing at most the given share.

    Only cut-offs that refuse at most `max_wrong_refusal_share` of the answerable
    questions are allowed. Among those, the ones that refuse the most unanswerable
    questions are best, and the lowest of them is returned: it refuses the fewest
    answerable questions. If no cut-off is allowed (answerable questions with no
    candidates at all already break the limit), the lowest candidate is returned.
    """
    candidates = _candidates(answerable, unanswerable)
    allowed = [c for c in candidates if refused(answerable, c) <= max_wrong_refusal_share * len(answerable)]
    if not allowed:
        return candidates[0]
    most = max(refused(unanswerable, c) for c in allowed)
    return min(c for c in allowed if refused(unanswerable, c) == most)


def balanced_cutoff(answerable: Sequence[float | None], unanswerable: Sequence[float | None]) -> tuple[float, float]:
    """The cut-off that maximises (share of unanswerable refused) + (share of answerable kept).

    This is Youden's J plus one. Ties go to the lower cut-off. Kept for the comparison in
    results/tuning.md; the system does not use it (see the module docstring).

    Returns (cutoff, objective).
    """
    best_cutoff = 0.0
    best_value = -1.0
    for cutoff in _candidates(answerable, unanswerable):
        value = refused(unanswerable, cutoff) / len(unanswerable) + 1 - refused(answerable, cutoff) / len(answerable)
        if value > best_value + 1e-12:
            best_value = value
            best_cutoff = cutoff
    return best_cutoff, best_value
