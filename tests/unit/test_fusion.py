from __future__ import annotations

import pytest

from ragbench.retrieval import HYBRID_SQL, SQL_BY_MODE, rrf


def test_rrf_by_hand() -> None:
    # Rank 1 in both lists with k = 60: 1/61 + 1/61.
    assert rrf([1, 1], 60) == pytest.approx(2 / 61)
    # Rank 3 dense, absent from keyword.
    assert rrf([3, None], 60) == pytest.approx(1 / 63)
    assert rrf([None, None], 60) == 0.0
    assert rrf([2, 5], 10) == pytest.approx(1 / 12 + 1 / 15)


def test_two_middling_ranks_beat_one_top_rank() -> None:
    # The point of fusion: found by both at rank 5 outranks found by one at rank 1.
    assert rrf([5, 5], 60) > rrf([1, None], 60)
    # A smaller constant rewards the top of a single list more: with k = 1 the order flips.
    assert rrf([5, 5], 1) < rrf([1, None], 1)


def test_fused_order_of_a_small_example() -> None:
    dense = {"a": 1, "b": 2, "c": 3}
    keyword = {"c": 1, "d": 2, "a": 3}
    scores = {item: rrf([dense.get(item), keyword.get(item)], 60) for item in "abcd"}
    assert sorted(scores, key=lambda item: -scores[item]) == ["a", "c", "b", "d"]
    assert scores["a"] == pytest.approx(scores["c"])  # ranks (1, 3) and (3, 1) tie; SQL breaks it by dense rank


def test_every_statement_takes_values_only_as_bound_parameters() -> None:
    for sql in SQL_BY_MODE.values():
        assert sql.lstrip().startswith("WITH")
        assert sql.count(";") == 0  # one statement
        assert "%(strategy)s" in sql and "%(candidates)s" in sql
        assert "{" not in sql and "}" not in sql  # no unfilled template fields
    assert "FULL OUTER JOIN" in HYBRID_SQL and "%(rrf_k)s" in HYBRID_SQL
    assert "websearch_to_tsquery" not in HYBRID_SQL
