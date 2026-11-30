from __future__ import annotations

import pytest

from ragbench.abstain import choose_cutoff, decide, signal_name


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


def test_cutoff_separates_two_clean_groups_at_the_midpoint() -> None:
    cutoff, value = choose_cutoff(answerable=[3.0, 4.0, 5.0], unanswerable=[-2.0, -1.0, 1.0])
    assert cutoff == 2.0  # midway between 1.0 and 3.0
    assert value == 2.0  # every unanswerable refused, every answerable kept


def test_cutoff_with_overlap_maximises_refused_plus_kept() -> None:
    # Candidates and their value (unanswerable refused share + answerable kept share):
    #   below everything: 0 + 1 = 1.00;  1.5: 1/3 + 1 = 1.33;  2.5: 1/3 + 3/4 = 1.08;
    #   3.5: 2/3 + 3/4 = 1.42;  4.5: 2/3 + 2/4 = 1.17;  5.5: 3/3 + 2/4 = 1.50;  6.5: 1 + 1/4 = 1.25
    cutoff, value = choose_cutoff(answerable=[2.0, 4.0, 6.0, 7.0], unanswerable=[1.0, 3.0, 5.0])
    assert cutoff == 5.5
    assert value == pytest.approx(1.5)


def test_ties_go_to_the_lower_cutoff() -> None:
    # 1.5 gives 1/2 + 1 = 1.5; 2.5 gives 1/2 + 1/2 = 1.0; 3.5 gives 1 + 1/2 = 1.5. The lower one wins.
    cutoff, value = choose_cutoff(answerable=[2.0, 4.0], unanswerable=[1.0, 3.0])
    assert cutoff == 1.5
    assert value == pytest.approx(1.5)


def test_questions_without_candidates_count_as_refused() -> None:
    cutoff, value = choose_cutoff(answerable=[3.0, None], unanswerable=[None, 1.0])
    assert cutoff == 2.0
    assert value == pytest.approx(1.0 + 0.5)  # the answerable question with no candidates is lost at any cut-off


def test_both_groups_are_required() -> None:
    with pytest.raises(ValueError, match="both groups"):
        choose_cutoff([], [1.0])
    with pytest.raises(ValueError, match="no scores"):
        choose_cutoff([None], [None])
