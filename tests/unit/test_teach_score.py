"""The accuracy scorer, the ceilings and the acceptance rule, against cases worked out by hand."""

from __future__ import annotations

import pytest

from ragbench.scoring import Span
from ragbench.teach.score import Outcome, accepts, evidence_covered, paired, summarize


def answerable(
    qid: str,
    kind: str = "exact_term",
    *,
    fact: bool = True,
    cited: bool = True,
    flagged: bool = False,
    refused: bool = False,
    in_front: bool = True,
) -> Outcome:
    return Outcome(qid, kind, True, refused, fact and not refused, cited and not refused, flagged, in_front)


def unanswerable(qid: str, refused: bool) -> Outcome:
    return Outcome(qid, "unanswerable", False, refused, False, False, False, False)


def test_an_answerable_question_needs_the_fact_a_covering_citation_and_clean_checks() -> None:
    assert answerable("a").correct
    assert not answerable("a", fact=False).correct
    assert not answerable("a", cited=False).correct
    assert not answerable("a", flagged=True).correct
    assert not answerable("a", refused=True).correct
    # Fact accuracy drops only the citation condition.
    assert answerable("a", cited=False).fact_correct
    assert not answerable("a", fact=False).fact_correct
    assert not answerable("a", flagged=True).fact_correct


def test_an_unanswerable_question_is_correct_when_refused() -> None:
    assert unanswerable("u", refused=True).correct and unanswerable("u", refused=True).fact_correct
    assert not unanswerable("u", refused=False).correct


def test_evidence_covered_any_or_all() -> None:
    first, second = Span("a", 10, 20), Span("a", 500, 520)
    chunks = [Span("a", 0, 100)]
    assert evidence_covered(chunks, [first, second], need_all=False)
    assert not evidence_covered(chunks, [first, second], need_all=True)
    assert evidence_covered([*chunks, Span("a", 400, 600)], [first, second], need_all=True)
    assert not evidence_covered([], [first], need_all=False)
    assert not evidence_covered(chunks, [], need_all=False)


def test_summary_and_ceilings_by_hand() -> None:
    outcomes = [
        answerable("q1"),  # correct
        answerable("q2", cited=False),  # fact without a covering citation
        answerable("q3", "paraphrase", fact=False, cited=False, in_front=False),  # retrieval miss
        answerable("q4", "paraphrase", refused=True),  # wrongly refused with the evidence in front
        answerable("q5", "paraphrase"),  # correct
        answerable("q6", "paraphrase", in_front=False, cited=False),  # fact from another excerpt
        unanswerable("u1", refused=True),
        unanswerable("u2", refused=False),
    ]
    summary = summarize(outcomes)
    assert summary["accuracy"]["count"] == 3 and summary["accuracy"]["n"] == 8
    assert summary["accuracy"]["share"] == pytest.approx(0.375)
    low, high = summary["accuracy"]["ci95"]
    assert 0 <= low < 0.375 < high <= 1
    assert summary["fact_accuracy"]["count"] == 5  # q1, q2, q5, q6 and u1
    assert summary["by_kind"]["exact_term"]["accuracy"]["count"] == 1
    assert summary["by_kind"]["paraphrase"]["accuracy"] == {
        **summary["by_kind"]["paraphrase"]["accuracy"],
        "count": 1,
        "n": 4,
    }
    assert summary["by_kind"]["unanswerable"]["accuracy"]["count"] == 1
    assert "multi_section" not in summary["by_kind"]
    ceilings = summary["ceilings"]
    assert ceilings["evidence_in_front"]["count"] == 4 and ceilings["evidence_in_front"]["n"] == 6
    assert ceilings["accuracy_with_evidence_in_front"]["count"] == 2  # q1 and q5 of q1, q2, q4, q5
    assert ceilings["accuracy_with_evidence_in_front"]["n"] == 4
    assert ceilings["accuracy_if_every_one_were_right"] == pytest.approx((4 + 2) / 8)
    assert summary["answerable"]["wrongly_refused"] == 1
    assert summary["answerable"]["fact_without_covering_citation"] == 2
    assert summary["unanswerable"]["refused"]["count"] == 1


def test_paired_comparison_by_hand() -> None:
    before = [answerable("a"), answerable("b", fact=False), answerable("c", fact=False), unanswerable("d", False)]
    after = [answerable("a", fact=False), answerable("b"), answerable("c"), unanswerable("d", True)]
    result = paired(before, after)
    assert result["correct_before"] == 1 and result["correct_after"] == 3
    assert result["only_before_correct"] == 1 and result["only_after_correct"] == 3
    assert result["mcnemar_p"] == pytest.approx(0.625)  # 2 * (C(4,0) + C(4,1)) / 16
    assert result["difference"] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="same questions"):
        paired(before, after[:3])


def test_the_acceptance_rule_takes_an_improvement_and_refuses_a_regression_or_a_tie() -> None:
    before = [answerable("a"), answerable("b", fact=False), answerable("c", fact=False)]
    better = [answerable("a"), answerable("b"), answerable("c", fact=False)]
    worse = [answerable("a", fact=False), answerable("b", fact=False), answerable("c", fact=False)]
    swapped = [answerable("a", fact=False), answerable("b"), answerable("c", fact=False)]  # one lost, one won
    assert accepts(before, better)
    assert not accepts(before, worse)
    assert not accepts(before, swapped)
    assert not accepts(before, before)
    with pytest.raises(ValueError, match="same questions"):
        accepts(before, better[:2])
