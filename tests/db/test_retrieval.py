"""The three retrieval statements against a real PostgreSQL with pgvector, on a corpus small enough to rank by hand."""

from __future__ import annotations

import pytest

from ragbench.db import vector_literal
from ragbench.models import EMBEDDING_DIM
from ragbench.retrieval import rrf as rrf_score
from ragbench.retrieval import search

from .conftest import Connection

pytestmark = pytest.mark.db


def unit(*weights: tuple[int, float]) -> list[float]:
    vector = [0.0] * EMBEDDING_DIM
    for index, weight in weights:
        vector[index] = weight
    return vector


# The query vector is the first axis. Cosine similarity to it is the first weight, so the dense order is known:
#   apple 1.0 > banana 0.8 > cherry 0.6 > damson 0.0 = elder 0.0
# The keyword order for the question "widget quota" is known too:
#   damson has both words twice, cherry both once, banana one of them, apple and elder none.
ROWS = [
    ("apple", "doc-a", unit((0, 1.0)), "Nothing relevant by words, the nearest vector."),
    ("banana", "doc-a", unit((0, 0.8), (1, 0.6)), "A widget is mentioned once here."),
    ("cherry", "doc-b", unit((0, 0.6), (1, 0.8)), "The widget quota is listed in this table."),
    ("damson", "doc-b", unit((1, 1.0)), "Widget quota. Widget quota. The widget quota again."),
    ("elder", "doc-a", unit((2, 1.0)), "Unrelated text about something else entirely."),
]
QUERY = unit((0, 1.0))


@pytest.fixture
def corpus(connection: Connection) -> dict[str, int]:
    for document in ("doc-a", "doc-b"):
        connection.execute(
            "INSERT INTO documents (id, title, file_name, sha256, pages, chars, sections)"
            " VALUES (%s, %s, 'f', 's', 1, 1, 1)",
            (document, document.upper()),
        )
    ids = {}
    for ordinal, (name, document, vector, body) in enumerate(ROWS):
        for strategy in ("section", "page_window"):
            row = connection.execute(
                "INSERT INTO chunks (document_id, strategy, ordinal, section_path, page_start, page_end, char_start,"
                " char_end, header, body, tokens, content_hash, embedding)"
                " VALUES (%s, %s, %s, %s, 1, 1, %s, %s, '', %s, 5, %s, %s::vector) RETURNING id",
                (
                    document,
                    strategy,
                    ordinal,
                    name,
                    ordinal * 100,
                    ordinal * 100 + 50,
                    body,
                    name,
                    vector_literal(vector),
                ),
            ).fetchone()
            assert row is not None
            if strategy == "section":
                ids[name] = int(str(row[0]))
    connection.commit()
    return ids


def names(result, ids: dict[str, int]) -> list[str]:  # type: ignore[no-untyped-def]
    by_id = {value: key for key, value in ids.items()}
    return [by_id[candidate.chunk_id] for candidate in result.candidates]


def run(connection: Connection, mode: str, question: str = "widget quota", **overrides):  # type: ignore[no-untyped-def]
    arguments = {"strategy": "section", "candidates": 10, "rrf_k": 60, "document": None, "exact": False}
    arguments.update(overrides)
    return search(connection, mode, question, QUERY, **arguments)


def test_dense_orders_by_cosine_distance(connection: Connection, corpus: dict[str, int]) -> None:
    result = run(connection, "dense", candidates=3)
    assert names(result, corpus) == ["apple", "banana", "cherry"]
    assert [c.dense_rank for c in result.candidates] == [1, 2, 3]
    assert [round(c.dense_score or 0, 4) for c in result.candidates] == [1.0, 0.8, 0.6]
    assert all(c.keyword_rank is None and c.keyword_score is None for c in result.candidates)
    assert [c.fused_rank for c in result.candidates] == [1, 2, 3]


def test_dense_reads_only_the_named_strategy(connection: Connection, corpus: dict[str, int]) -> None:
    result = run(connection, "dense")
    assert len(result.candidates) == len(ROWS)
    assert {c.strategy for c in result.candidates} == {"section"}
    other = run(connection, "dense", strategy="page_window")
    assert {c.strategy for c in other.candidates} == {"page_window"}
    assert not {c.chunk_id for c in other.candidates} & set(corpus.values())
    assert run(connection, "dense", strategy="no_such_strategy").candidates == []


def test_keyword_is_an_or_query_ranked_by_cover_density(connection: Connection, corpus: dict[str, int]) -> None:
    result = run(connection, "keyword")
    assert names(result, corpus) == ["damson", "cherry", "banana"]  # banana has only one of the two words
    assert [c.keyword_rank for c in result.candidates] == [1, 2, 3]
    scores = [c.keyword_score or 0.0 for c in result.candidates]
    assert scores == sorted(scores, reverse=True) and scores[-1] > 0
    assert all(c.dense_rank is None for c in result.candidates)


def test_keyword_stems_and_drops_stop_words(connection: Connection, corpus: dict[str, int]) -> None:
    result = run(connection, "keyword", question="What are the quotas of the widgets?")
    assert names(result, corpus) == ["damson", "cherry", "banana"]
    assert run(connection, "keyword", question="the of and").candidates == []  # only stop words: no query, no rows
    assert run(connection, "keyword", question="").candidates == []
    assert run(connection, "keyword", question="zebra").candidates == []


def test_question_text_is_never_parsed_as_sql_or_as_tsquery_syntax(
    connection: Connection, corpus: dict[str, int]
) -> None:
    hostile = [
        "widget'); DROP TABLE chunks; --",
        "widget & | ! ( ) <-> :* quota",
        "'widget' \\ ''quota'' \\\\",
        "widget %(strategy)s %s {} quota",
        "widget\x00quota" if False else "widget\tquota\nquota",
    ]
    for question in hostile:
        for mode in ("keyword", "hybrid"):
            result = run(connection, mode, question=question)
            assert "damson" in names(result, corpus), question
    count = connection.execute("SELECT count(*) FROM chunks").fetchone()
    assert count is not None and count[0] == 2 * len(ROWS)


def test_hybrid_is_one_statement_and_matches_the_formula(connection: Connection, corpus: dict[str, int]) -> None:
    result = run(connection, "hybrid")
    assert result.sql.count(";") == 0
    by_name = dict(zip(names(result, corpus), result.candidates, strict=True))
    assert set(by_name) == {"apple", "banana", "cherry", "damson", "elder"}  # the union of the two lists
    assert (by_name["cherry"].dense_rank, by_name["cherry"].keyword_rank) == (3, 2)
    assert (by_name["banana"].dense_rank, by_name["banana"].keyword_rank) == (2, 3)
    assert (by_name["apple"].dense_rank, by_name["apple"].keyword_rank) == (1, None)
    assert by_name["damson"].keyword_rank == 1 and by_name["damson"].dense_rank in {4, 5}
    for candidate in result.candidates:
        expected = rrf_score([candidate.dense_rank, candidate.keyword_rank], 60)
        assert candidate.fused_score == pytest.approx(expected, abs=1e-12)
    # damson (dense 4, keyword 1): 1/64 + 1/61 = 0.032018. banana (2, 3) and cherry (3, 2): 1/62 + 1/63 = 0.032002,
    # a tie that the better dense rank wins. apple (1, none): 1/61 = 0.016393. elder (5, none): 1/65.
    assert names(result, corpus) == ["damson", "banana", "cherry", "apple", "elder"]
    assert [c.fused_rank for c in result.candidates] == [1, 2, 3, 4, 5]
    fused = [c.fused_score or 0.0 for c in result.candidates]
    assert fused == sorted(fused, reverse=True)


def test_hybrid_fusion_constant_changes_the_order(connection: Connection, corpus: dict[str, int]) -> None:
    # With k = 60, damson (keyword 1, dense 4) scores 1/61 + 1/64 and beats apple (dense 1 only, 1/61).
    order = names(run(connection, "hybrid", rrf_k=60), corpus)
    assert order.index("damson") < order.index("apple")
    for candidate in run(connection, "hybrid", rrf_k=1).candidates:
        assert candidate.fused_score == pytest.approx(rrf_score([candidate.dense_rank, candidate.keyword_rank], 1))


def test_hybrid_keeps_the_candidate_count(connection: Connection, corpus: dict[str, int]) -> None:
    result = run(connection, "hybrid", candidates=2)
    assert len(result.candidates) == 2
    # Each list was cut to 2 first: dense {apple, banana}, keyword {damson, cherry}; no chunk is in both.
    assert set(names(result, corpus)) <= {"apple", "banana", "damson", "cherry"}
    assert names(result, corpus)[0] in {"apple", "damson"}


def test_hybrid_with_no_keyword_match_falls_back_to_the_dense_order(
    connection: Connection, corpus: dict[str, int]
) -> None:
    result = run(connection, "hybrid", question="zebra", candidates=3)
    assert names(result, corpus) == ["apple", "banana", "cherry"]
    assert all(c.keyword_rank is None for c in result.candidates)


def test_document_filter_applies_to_both_lists(connection: Connection, corpus: dict[str, int]) -> None:
    for mode in ("dense", "keyword", "hybrid"):
        result = run(connection, mode, document="doc-b")
        assert result.candidates and {c.document_id for c in result.candidates} == {"doc-b"}
    assert names(run(connection, "dense", document="doc-b"), corpus)[0] == "cherry"
    assert names(run(connection, "keyword", document="doc-a"), corpus) == ["banana"]
    assert run(connection, "hybrid", document="doc-c").candidates == []


def test_exact_scan_and_index_scan_agree_here(connection: Connection, corpus: dict[str, int]) -> None:
    for mode in ("dense", "hybrid"):
        indexed = run(connection, mode)
        exact = run(connection, mode, exact=True)
        assert [c.chunk_id for c in indexed.candidates] == [c.chunk_id for c in exact.candidates]
        assert exact.settings != indexed.settings


def test_the_dense_statement_can_use_the_partial_hnsw_index(connection: Connection, corpus: dict[str, int]) -> None:
    from ragbench.retrieval import DENSE_SQL

    with connection.cursor() as cursor:
        cursor.execute("SET LOCAL enable_seqscan = off")
        cursor.execute(
            ("EXPLAIN " + DENSE_SQL).encode(),
            {"strategy": "section", "document": None, "candidates": 3, "embedding": vector_literal(QUERY)},
        )
        plan = "\n".join(str(row[0]) for row in cursor.fetchall())
    connection.rollback()
    assert "chunks_hnsw_section" in plan


def test_parameters_shown_to_the_caller_do_not_dump_the_vector(connection: Connection, corpus: dict[str, int]) -> None:
    result = run(connection, "hybrid")
    assert result.parameters["embedding"] == f"[{EMBEDDING_DIM} floats]"
    assert result.parameters["question"] == "widget quota"
    assert result.milliseconds > 0


def test_modes_are_validated(connection: Connection, corpus: dict[str, int]) -> None:
    with pytest.raises(ValueError, match="unknown search mode"):
        run(connection, "fuzzy")
    with pytest.raises(ValueError, match="embedding"):
        search(connection, "dense", "q", None, strategy="section", candidates=3, rrf_k=60)
