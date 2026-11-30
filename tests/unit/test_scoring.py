"""The metrics against cases worked out by hand."""

from __future__ import annotations

import pytest

from ragbench.scoring import (
    Span,
    bootstrap_interval,
    covers,
    first_full_rank,
    hit_at,
    mcnemar_exact,
    mean,
    paired_bootstrap_interval,
    percentile,
    reciprocal_rank,
)


def test_a_chunk_covers_a_quote_only_when_it_contains_all_of_it() -> None:
    quote = Span("a", 100, 150)
    assert covers(Span("a", 100, 150), quote)
    assert covers(Span("a", 50, 300), quote)
    assert not covers(Span("a", 101, 300), quote)  # starts one character late
    assert not covers(Span("a", 50, 149), quote)  # ends one character early
    assert not covers(Span("b", 50, 300), quote)  # same offsets, another document


def test_rank_of_the_first_covering_chunk() -> None:
    quote = Span("a", 100, 150)
    ranked = [Span("a", 0, 90), Span("b", 0, 500), Span("a", 90, 200), Span("a", 100, 150)]
    assert first_full_rank(ranked, [quote], need_all=False) == 3
    assert first_full_rank(ranked[:2], [quote], need_all=False) is None
    assert first_full_rank([], [quote], need_all=False) is None


def test_alternative_quotes_take_the_best_rank_and_required_quotes_the_worst() -> None:
    first = Span("a", 10, 20)
    second = Span("a", 500, 520)
    ranked = [Span("a", 400, 600), Span("a", 300, 350), Span("a", 0, 100)]
    assert first_full_rank(ranked, [first, second], need_all=False) == 1
    assert first_full_rank(ranked, [first, second], need_all=True) == 3  # both are in hand only at rank 3
    assert first_full_rank(ranked[:2], [first, second], need_all=True) is None
    one_chunk_has_both = [Span("a", 0, 1000)]
    assert first_full_rank(one_chunk_has_both, [first, second], need_all=True) == 1


def test_a_question_without_evidence_is_an_error() -> None:
    with pytest.raises(ValueError, match="evidence"):
        first_full_rank([Span("a", 0, 1)], [], need_all=False)


def test_hit_and_reciprocal_rank() -> None:
    assert [hit_at(rank, 5) for rank in (1, 5, 6, None)] == [1, 1, 0, 0]
    assert hit_at(1, 1) == 1 and hit_at(2, 1) == 0
    assert reciprocal_rank(1) == 1.0
    assert reciprocal_rank(4) == 0.25
    assert reciprocal_rank(10) == 0.1
    assert reciprocal_rank(11) == 0.0  # beyond the cutoff of 10
    assert reciprocal_rank(None) == 0.0
    # Ranks 1, 2, none, 4 -> MRR@10 = (1 + 0.5 + 0 + 0.25) / 4
    assert mean([reciprocal_rank(rank) for rank in (1, 2, None, 4)]) == pytest.approx(0.4375)


def test_percentile_interpolates() -> None:
    values = [1.0, 2.0, 3.0, 4.0, 5.0]
    assert percentile(values, 0.0) == 1.0
    assert percentile(values, 1.0) == 5.0
    assert percentile(values, 0.5) == 3.0
    assert percentile(values, 0.25) == 2.0
    assert percentile([10.0, 20.0], 0.95) == pytest.approx(19.5)
    assert percentile([7.0], 0.95) == 7.0


def test_bootstrap_interval_degenerate_cases() -> None:
    assert bootstrap_interval([1.0] * 20) == (1.0, 1.0)
    assert bootstrap_interval([0.0] * 20) == (0.0, 0.0)


def test_bootstrap_interval_is_seeded_and_brackets_the_mean() -> None:
    values = [1.0] * 30 + [0.0] * 10  # mean 0.75
    low, high = bootstrap_interval(values, resamples=4000, seed=7)
    assert (low, high) == bootstrap_interval(values, resamples=4000, seed=7)
    assert low < 0.75 < high
    # The normal approximation for p=0.75, n=40 is 0.75 +/- 1.96 * 0.0685 = [0.616, 0.884].
    assert low == pytest.approx(0.616, abs=0.03)
    assert high == pytest.approx(0.884, abs=0.03)
    wide_low, wide_high = bootstrap_interval(values[:8] + values[-2:], resamples=4000, seed=7)
    assert wide_high - wide_low > high - low  # fewer questions, wider interval


def test_paired_bootstrap_keeps_pairs_together() -> None:
    a = [0.0, 1.0] * 20
    b = [x + 0.1 for x in a]  # b is better by exactly 0.1 on every question
    low, high = paired_bootstrap_interval(a, b, resamples=2000, seed=3)
    assert low == pytest.approx(0.1)
    assert high == pytest.approx(0.1)
    with pytest.raises(ValueError, match="same length"):
        paired_bootstrap_interval([1.0], [1.0, 0.0])


def test_mcnemar_exact_against_hand_computed_values() -> None:
    # 1 question only a got, 6 only b got: 2 * (C(7,0) + C(7,1)) / 2^7 = 16 / 128.
    a = [1] + [0] * 6 + [1, 1, 0]
    b = [0] + [1] * 6 + [1, 1, 0]
    assert mcnemar_exact(a, b) == (1, 6, pytest.approx(0.125))
    # 0 against 5: 2 * 1 / 32.
    assert mcnemar_exact([0] * 5, [1] * 5) == (0, 5, pytest.approx(0.0625))
    # 0 against 6: 2 / 64 = 0.03125, the smallest split that is significant at 0.05.
    assert mcnemar_exact([0] * 6, [1] * 6)[2] == pytest.approx(0.03125)
    # An even split and no discordant pairs both give 1.
    assert mcnemar_exact([1, 0], [0, 1]) == (1, 1, 1.0)
    assert mcnemar_exact([1, 0, 1], [1, 0, 1]) == (0, 0, 1.0)
    with pytest.raises(ValueError, match="same length"):
        mcnemar_exact([1], [1, 0])
