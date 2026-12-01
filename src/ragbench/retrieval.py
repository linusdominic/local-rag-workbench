"""Candidate retrieval: dense, keyword, or both fused, each as ONE SQL statement.

The statement text is built from fixed fragments. Every value (the question, its
embedding, the strategy, the document filter, the counts, the fusion constant) is a
bound parameter, so nothing a user types becomes SQL.

Keyword search. `websearch_to_tsquery` joins the words of a question with AND, and a
natural-language question almost never has all of its words in one chunk, so it would
return nothing. The query here is an OR of the question's lexemes instead. PostgreSQL
builds it: `to_tsvector('english', question)` removes stop words and stems the rest,
`unnest` lists the lexemes, and they are joined with `|` after `quote_literal`. The
question text itself is never parsed as tsquery syntax. Ranking is `ts_rank_cd`
(cover density). It has no inverse document frequency, which is why this is called
keyword search and not BM25.

Fusion. Reciprocal rank fusion: score = sum over the lists of 1 / (k + rank).
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

import psycopg

from ragbench.db import vector_literal

SEARCH_MODES = ("dense", "keyword", "hybrid")

# Fragments. %(name)s are psycopg bound parameters.
_FILTER = "strategy = %(strategy)s AND (%(document)s::text IS NULL OR document_id = %(document)s::text)"

_DENSE_CTE = f"""dense AS (
    SELECT id, distance, row_number() OVER (ORDER BY distance, id) AS rank
    FROM (
        SELECT id, embedding <=> %(embedding)s::vector AS distance
        FROM chunks
        WHERE {_FILTER} AND embedding IS NOT NULL
        ORDER BY embedding <=> %(embedding)s::vector
        LIMIT %(candidates)s
    ) AS nearest
)"""

_KEYWORD_CTE = f"""terms AS (
    SELECT string_agg(quote_literal(lexeme), ' | ')::tsquery AS query
    FROM unnest(to_tsvector('english', %(question)s))
),
keyword AS (
    SELECT id, score, row_number() OVER (ORDER BY score DESC, id) AS rank
    FROM (
        SELECT chunks.id, ts_rank_cd(chunks.tsv, terms.query) AS score
        FROM chunks, terms
        WHERE {_FILTER} AND chunks.tsv @@ terms.query
        ORDER BY score DESC, chunks.id
        LIMIT %(candidates)s
    ) AS matched
)"""

_COLUMNS = """c.id, c.document_id, c.strategy, c.ordinal, c.section_path, c.page_start, c.page_end,
       c.char_start, c.char_end, c.header, c.body, c.tokens"""

DENSE_SQL = f"""WITH {_DENSE_CTE}
SELECT {_COLUMNS},
       dense.rank AS dense_rank, 1 - dense.distance AS dense_score,
       NULL::bigint AS keyword_rank, NULL::real AS keyword_score,
       dense.rank AS fused_rank, NULL::double precision AS fused_score
FROM dense JOIN chunks c USING (id)
ORDER BY dense.rank"""

KEYWORD_SQL = f"""WITH {_KEYWORD_CTE}
SELECT {_COLUMNS},
       NULL::bigint AS dense_rank, NULL::double precision AS dense_score,
       keyword.rank AS keyword_rank, keyword.score AS keyword_score,
       keyword.rank AS fused_rank, NULL::double precision AS fused_score
FROM keyword JOIN chunks c USING (id)
ORDER BY keyword.rank"""

HYBRID_SQL = f"""WITH {_DENSE_CTE},
{_KEYWORD_CTE},
fused AS (
    SELECT id,
           dense.rank AS dense_rank, 1 - dense.distance AS dense_score,
           keyword.rank AS keyword_rank, keyword.score AS keyword_score,
           coalesce(1.0 / (%(rrf_k)s + dense.rank), 0) + coalesce(1.0 / (%(rrf_k)s + keyword.rank), 0) AS fused_score
    FROM dense FULL OUTER JOIN keyword USING (id)
),
ranked AS (
    SELECT fused.*,
           row_number() OVER (
               ORDER BY fused_score DESC, dense_rank NULLS LAST, keyword_rank NULLS LAST, id
           ) AS fused_rank
    FROM fused
)
SELECT {_COLUMNS},
       ranked.dense_rank, ranked.dense_score, ranked.keyword_rank, ranked.keyword_score,
       ranked.fused_rank, ranked.fused_score
FROM ranked JOIN chunks c USING (id)
WHERE ranked.fused_rank <= %(candidates)s
ORDER BY ranked.fused_rank"""

SQL_BY_MODE = {"dense": DENSE_SQL, "keyword": KEYWORD_SQL, "hybrid": HYBRID_SQL}

# Session settings for a dense scan through the HNSW index. With a document filter the
# index returns rows the WHERE clause rejects; the iterative scan (pgvector 0.8) keeps
# reading the graph until the LIMIT is filled.
DEFAULT_EF_SEARCH = 100


def hnsw_settings(ef_search: int = DEFAULT_EF_SEARCH) -> tuple[str, ...]:
    """The two SET LOCAL statements for an index scan. ef_search is an integer from code, never user text."""
    if not 1 <= ef_search <= 1000:
        raise ValueError("ef_search must be between 1 and 1000")
    return (f"SET LOCAL hnsw.ef_search = {int(ef_search)}", "SET LOCAL hnsw.iterative_scan = strict_order")


HNSW_SETTINGS = hnsw_settings()
# Session settings that force an exact scan, for the comparison against the index.
EXACT_SETTINGS = ("SET LOCAL enable_indexscan = off", "SET LOCAL enable_bitmapscan = off")


@dataclass
class Candidate:
    chunk_id: int
    document_id: str
    strategy: str
    ordinal: int
    section_path: str
    page_start: int
    page_end: int
    char_start: int
    char_end: int
    header: str
    body: str
    tokens: int
    dense_rank: int | None
    dense_score: float | None
    keyword_rank: int | None
    keyword_score: float | None
    fused_rank: int
    fused_score: float | None
    rerank_rank: int | None = None
    rerank_score: float | None = None

    @property
    def text_for_models(self) -> str:
        """What is embedded, reranked and shown to the answer model: header, then body."""
        return f"{self.header}\n{self.body}" if self.header else self.body


@dataclass
class SearchResult:
    candidates: list[Candidate]
    sql: str
    parameters: dict[str, Any]
    milliseconds: float
    settings: tuple[str, ...] = field(default_factory=tuple)


def _optional_int(value: object) -> int | None:
    return None if value is None else int(str(value))


def _optional_float(value: object) -> float | None:
    return None if value is None else float(str(value))


def search(
    connection: psycopg.Connection[tuple[object, ...]],
    mode: str,
    question: str,
    embedding: list[float] | None,
    strategy: str,
    candidates: int,
    rrf_k: int,
    document: str | None = None,
    exact: bool = False,
    ef_search: int = DEFAULT_EF_SEARCH,
) -> SearchResult:
    """Run one retrieval statement and return its rows in fused order."""
    if mode not in SQL_BY_MODE:
        raise ValueError(f"unknown search mode: {mode}")
    if mode != "keyword" and embedding is None:
        raise ValueError("dense and hybrid search need the question's embedding")
    sql = SQL_BY_MODE[mode]
    parameters: dict[str, Any] = {"strategy": strategy, "document": document, "candidates": candidates}
    if mode != "keyword":
        parameters["embedding"] = vector_literal(embedding or [])
    if mode != "dense":
        parameters["question"] = question
    if mode == "hybrid":
        parameters["rrf_k"] = rrf_k
    settings = EXACT_SETTINGS if exact else hnsw_settings(ef_search)
    started = time.perf_counter()
    with connection.cursor() as cursor:
        for statement in settings:
            cursor.execute(statement.encode())
        cursor.execute(sql.encode(), parameters)
        rows = cursor.fetchall()
    connection.rollback()  # read-only: ends the transaction and drops the SET LOCALs
    elapsed = (time.perf_counter() - started) * 1000.0
    found = [
        Candidate(
            chunk_id=int(str(row[0])),
            document_id=str(row[1]),
            strategy=str(row[2]),
            ordinal=int(str(row[3])),
            section_path=str(row[4]),
            page_start=int(str(row[5])),
            page_end=int(str(row[6])),
            char_start=int(str(row[7])),
            char_end=int(str(row[8])),
            header=str(row[9]),
            body=str(row[10]),
            tokens=int(str(row[11])),
            dense_rank=_optional_int(row[12]),
            dense_score=_optional_float(row[13]),
            keyword_rank=_optional_int(row[14]),
            keyword_score=_optional_float(row[15]),
            fused_rank=int(str(row[16])),
            fused_score=_optional_float(row[17]),
        )
        for row in rows
    ]
    shown = {k: (f"[{len(embedding or [])} floats]" if k == "embedding" else v) for k, v in parameters.items()}
    return SearchResult(candidates=found, sql=sql, parameters=shown, milliseconds=elapsed, settings=settings)


def rrf(ranks: list[int | None], k: int) -> float:
    """Reciprocal rank fusion score of one item from its rank in each list (None = absent).

    The same formula as the fused CTE above; the unit tests check the two against each other.
    """
    return sum(1.0 / (k + rank) for rank in ranks if rank is not None)
