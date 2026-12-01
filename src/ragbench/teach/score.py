"""Accuracy, defined once and scored without a judge model.

An answerable question is correct when the answer contains the expected fact (every
`must_include` pattern), cites at least one excerpt that covers the evidence quote (every
quote for a multi-section question) and passes the answer checks. An unanswerable
question is correct when the system refuses. Accuracy is correct over all questions.

Two more numbers are reported beside it, never in place of it:

- fact accuracy: the same without the citation condition;
- the ceilings: for how many answerable questions retrieval put the evidence among the
  excerpts the student was given, and accuracy among those.

Pure functions. The inputs are plain values so the cases in the tests can be worked out
by hand.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ragbench.evalset import KINDS
from ragbench.scoring import Span, bootstrap_interval, covers, mcnemar_exact, mean, paired_bootstrap_interval


@dataclass(frozen=True)
class Outcome:
    id: str
    kind: str
    answerable: bool
    refused: bool
    contains_fact: bool
    cited_covering: bool
    flagged: bool
    evidence_in_front: bool

    @property
    def correct(self) -> bool:
        if not self.answerable:
            return self.refused
        return not self.refused and self.contains_fact and self.cited_covering and not self.flagged

    @property
    def fact_correct(self) -> bool:
        if not self.answerable:
            return self.refused
        return not self.refused and self.contains_fact and not self.flagged


def evidence_covered(chunks: Sequence[Span], quotes: Sequence[Span], need_all: bool) -> bool:
    """Do these chunks cover the evidence: any quote, or every quote when all are needed?"""
    if not quotes:
        return False
    found = [any(covers(chunk, quote) for chunk in chunks) for quote in quotes]
    return all(found) if need_all else any(found)


def rate(values: Sequence[bool]) -> dict[str, Any]:
    """Count, share and a 95% bootstrap interval of a list of per-question outcomes."""
    if not values:
        return {"n": 0, "count": 0, "share": None, "ci95": None}
    numbers = [1.0 if value else 0.0 for value in values]
    low, high = bootstrap_interval(numbers)
    return {
        "n": len(values),
        "count": sum(values),
        "share": round(mean(numbers), 4),
        "ci95": [round(low, 4), round(high, 4)],
    }


def summarize(outcomes: Sequence[Outcome]) -> dict[str, Any]:
    answerable = [o for o in outcomes if o.answerable]
    unanswerable = [o for o in outcomes if not o.answerable]
    in_front = [o for o in answerable if o.evidence_in_front]
    by_kind = {}
    for kind in KINDS:
        members = [o for o in outcomes if o.kind == kind]
        if members:
            by_kind[kind] = {
                "accuracy": rate([o.correct for o in members]),
                "fact_accuracy": rate([o.fact_correct for o in members]),
            }
    return {
        "questions": len(outcomes),
        "accuracy": rate([o.correct for o in outcomes]),
        "fact_accuracy": rate([o.fact_correct for o in outcomes]),
        "by_kind": by_kind,
        "answerable": {
            "accuracy": rate([o.correct for o in answerable]),
            "wrongly_refused": sum(1 for o in answerable if o.refused),
            "contains_fact": sum(1 for o in answerable if o.contains_fact and not o.refused),
            "cited_covering": sum(1 for o in answerable if o.cited_covering and not o.refused),
            "fact_without_covering_citation": sum(
                1 for o in answerable if o.contains_fact and not o.cited_covering and not o.refused
            ),
            "flagged": sum(1 for o in answerable if o.flagged and not o.refused),
        },
        "unanswerable": {"refused": rate([o.refused for o in unanswerable])},
        "ceilings": {
            # The share of answerable questions whose evidence was among the excerpts given to the student.
            "evidence_in_front": rate([o.evidence_in_front for o in answerable]),
            # Accuracy among those questions: what the student does with the evidence in front of it.
            "accuracy_with_evidence_in_front": rate([o.correct for o in in_front]),
            # The most accuracy this retrieval allows: every such question right, every unanswerable one refused.
            "accuracy_if_every_one_were_right": round((len(in_front) + len(unanswerable)) / len(outcomes), 4)
            if outcomes
            else None,
        },
    }


def paired(before: Sequence[Outcome], after: Sequence[Outcome]) -> dict[str, Any]:
    """Before against after on the same questions: exact McNemar test and a paired bootstrap interval."""
    if [o.id for o in before] != [o.id for o in after]:
        raise ValueError("the two runs are not over the same questions in the same order")
    a = [1 if o.correct else 0 for o in before]
    b = [1 if o.correct else 0 for o in after]
    only_before, only_after, p_value = mcnemar_exact(a, b)
    low, high = paired_bootstrap_interval([float(x) for x in a], [float(x) for x in b])
    return {
        "questions": len(a),
        "correct_before": sum(a),
        "correct_after": sum(b),
        "only_before_correct": only_before,
        "only_after_correct": only_after,
        "mcnemar_p": round(p_value, 4),
        "difference": round((sum(b) - sum(a)) / len(a), 4) if a else None,
        "difference_ci95": [round(low, 4), round(high, 4)],
    }


def accepts(before: Sequence[Outcome], after: Sequence[Outcome]) -> bool:
    """The acceptance rule of the coaching loop: strictly more questions correct, same questions.

    A tie is a rejection: a longer playbook that changes nothing is not kept.
    """
    if [o.id for o in before] != [o.id for o in after]:
        raise ValueError("the two runs are not over the same questions in the same order")
    return sum(1 for o in after if o.correct) > sum(1 for o in before if o.correct)
