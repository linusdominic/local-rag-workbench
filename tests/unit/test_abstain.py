from __future__ import annotations

import pytest

from ragbench.abstain import balanced_cutoff, choose_cutoff, decide, refused, signal_name


def test_signal_follows_the_configuration() -> None:
    assert signal_name("dense", True) == "rerank"
    assert signal_name("keyword", True) == "rerank"
    assert signal_name("hybrid", False) == "dense"
    assert signal_name("dense", False) == "dense"
    assert signal_name("keyword", False) == "keyword"
    with pytest.raises(ValueError, match="unknown"):
        signal_name("fuzzy", False)


def test_refuse_below_the_cutoff_or_without_candidates() -> None:
    assert decide("rerank", 1.9, 2.0).abstain
    assert not decide("rerank", 2.0, 2.0).abstain  # at the cut-off is kept
    assert not decide("rerank", 5.0, 2.0).abstain
    assert decide("rerank", None, -100.0).abstain  # nothing retrieved
    decision = decide("dense", 0.41, 0.5)
    assert (decision.signal, decision.score, decision.cutoff) == ("dense", 0.41, 0.5)


def test_cutoff_separates_two_clean_groups_just_above_the_unanswerable_ones() -> None:
    cutoff = choose_cutoff(answerable=[3.0, 4.0, 5.0], unanswerable=[-2.0, -1.0, 1.0])
    assert cutoff == 2.0  # midway between 1.0 and 3.0: everything refused that should be, nothing else
    assert refused([-2.0, -1.0, 1.0], cutoff) == 3 and refused([3.0, 4.0, 5.0], cutoff) == 0


def test_cutoff_respects_the_cap_on_wrong_refusals() -> None:
    answerable = [2.0, 4.0, 6.0, 7.0]
    unanswerable = [1.0, 3.0, 5.0]
    # Candidates: below everything, 1.5, 2.5, 3.5, 4.5, 5.5, 6.5.
    # No answerable question may be refused: only cut-offs up to 2.0 are allowed. 1.5 refuses one unanswerable.
    assert choose_cutoff(answerable, unanswerable, max_wrong_refusal_share=0.0) == 1.5
    # One of four may be refused: up to 3.5, which refuses two unanswerable (2.5 would refuse one).
    assert choose_cutoff(answerable, unanswerable, max_wrong_refusal_share=0.25) == 3.5
    # Two of four: 5.5 refuses all three unanswerable.
    assert choose_cutoff(answerable, unanswerable, max_wrong_refusal_share=0.5) == 5.5
    # Any share: still 5.5. A higher cut-off refuses more answerable questions and no more unanswerable ones.
    assert choose_cutoff(answerable, unanswerable, max_wrong_refusal_share=1.0) == 5.5


def test_default_cap_is_five_percent() -> None:
    answerable = [float(score) for score in range(10, 50)]  # 40 questions: at most 2 may be refused
    unanswerable = [0.0, 10.5, 11.5, 12.5]
    cutoff = choose_cutoff(answerable, unanswerable)
    assert cutoff == 11.75  # refuses 10 and 11 (two answerable) and the unanswerable 0.0, 10.5 and 11.5
    assert refused(answerable, cutoff) == 2 and refused(unanswerable, cutoff) == 3


def test_among_equally_good_cutoffs_the_lowest_is_taken() -> None:
    # 2.5 and 6.0 both refuse the one unanswerable question; 6.0 would also refuse an answerable one.
    assert choose_cutoff([4.0, 8.0], [1.0], max_wrong_refusal_share=0.5) == 2.5


def test_questions_without_candidates_count_as_refused() -> None:
    assert refused([None, 1.0, 3.0], 2.0) == 2
    # Half of the answerable questions have no candidates: no cut-off meets a 5% cap, the lowest is returned.
    assert choose_cutoff([3.0, None], [None, 1.0]) == 0.0
    assert choose_cutoff([3.0, None], [None, 1.0], max_wrong_refusal_share=0.5) == 2.0


def test_balanced_rule_maximises_refused_plus_kept() -> None:
    # Value = unanswerable refused share + answerable kept share, per candidate:
    #   below everything: 0 + 1 = 1.00;  1.5: 1/3 + 1 = 1.33;  2.5: 1/3 + 3/4 = 1.08;
    #   3.5: 2/3 + 3/4 = 1.42;  4.5: 2/3 + 2/4 = 1.17;  5.5: 3/3 + 2/4 = 1.50;  6.5: 1 + 1/4 = 1.25
    cutoff, value = balanced_cutoff(answerable=[2.0, 4.0, 6.0, 7.0], unanswerable=[1.0, 3.0, 5.0])
    assert cutoff == 5.5
    assert value == pytest.approx(1.5)
    # A tie (1.5 and 3.5 both give 1.5) goes to the lower cut-off.
    assert balanced_cutoff(answerable=[2.0, 4.0], unanswerable=[1.0, 3.0]) == (1.5, pytest.approx(1.5))


def test_both_groups_are_required() -> None:
    with pytest.raises(ValueError, match="both groups"):
        choose_cutoff([], [1.0])
    with pytest.raises(ValueError, match="no scores"):
        choose_cutoff([None], [None])
    with pytest.raises(ValueError, match="both groups"):
        balanced_cutoff([1.0], [])
