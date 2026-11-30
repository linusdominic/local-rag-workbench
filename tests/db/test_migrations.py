from __future__ import annotations

import pytest

from ragbench.db import migrate

from .conftest import Connection

pytestmark = pytest.mark.db


def test_migrations_apply_once_in_order(connection: Connection, migrated: list[str]) -> None:
    assert migrated == ["001_init.sql", "002_hnsw.sql", "003_ingest_runs.sql"]
    assert migrate(connection) == []  # a second run finds nothing to do
    rows = connection.execute("SELECT name FROM schema_migrations ORDER BY name").fetchall()
    assert [row[0] for row in rows] == migrated


def test_schema_has_the_vector_column_the_generated_tsvector_and_the_indexes(connection: Connection) -> None:
    assert connection.execute("SELECT extname FROM pg_extension WHERE extname = 'vector'").fetchone() is not None
    columns = {
        row[0]: (row[1], row[2])
        for row in connection.execute(
            "SELECT column_name, format_type(a.atttypid, a.atttypmod), is_generated "
            "FROM information_schema.columns c "
            "JOIN pg_attribute a ON a.attrelid = 'chunks'::regclass AND a.attname = c.column_name "
            "WHERE c.table_name = 'chunks'"
        ).fetchall()
    }
    assert columns["embedding"] == ("vector(1024)", "NEVER")
    assert columns["tsv"] == ("tsvector", "ALWAYS")
    indexes = {
        row[0]: row[1]
        for row in connection.execute(
            "SELECT indexname, indexdef FROM pg_indexes WHERE tablename = 'chunks'"
        ).fetchall()
    }
    for name, strategy in (("chunks_hnsw_page_window", "page_window"), ("chunks_hnsw_section", "section")):
        definition = str(indexes[name])
        assert "USING hnsw (embedding vector_cosine_ops)" in definition
        assert f"WHERE (strategy = '{strategy}'::text)" in definition
    assert "USING gin (tsv)" in str(indexes["chunks_tsv"])


def test_generated_tsvector_indexes_header_and_body(connection: Connection) -> None:
    connection.execute(
        "INSERT INTO documents (id, title, file_name, sha256, pages, chars, sections)"
        " VALUES ('d', 't', 'f', 's', 1, 1, 1)"
    )
    connection.execute(
        "INSERT INTO chunks (document_id, strategy, ordinal, section_path, page_start, page_end, char_start, char_end,"
        " header, body, tokens, content_hash) VALUES ('d', 'section', 0, 'p', 1, 1, 0, 5,"
        " 'Guide > Quotas', 'Running the InvokeWidget operation', 5, 'h')"
    )
    row = connection.execute("SELECT tsv::text FROM chunks").fetchone()
    assert row is not None
    for lexeme in ("'quota'", "'invokewidget'", "'run'", "'oper'"):
        assert lexeme in str(row[0])


def test_spans_are_checked(connection: Connection) -> None:
    import psycopg

    connection.execute(
        "INSERT INTO documents (id, title, file_name, sha256, pages, chars, sections)"
        " VALUES ('d', 't', 'f', 's', 1, 1, 1)"
    )
    with pytest.raises(psycopg.errors.CheckViolation):
        connection.execute(
            "INSERT INTO chunks (document_id, strategy, ordinal, section_path, page_start, page_end, char_start,"
            " char_end, header, body, tokens, content_hash) VALUES ('d', 'section', 0, '', 1, 1, 9, 9, '', 'x', 1, 'h')"
        )
