"""The one database step of tuning: copying the chosen section size into the strategy 'section'."""

from __future__ import annotations

import pytest

from ragbench.ingest import ingest_document
from ragbench.parse import ParsedDocument
from ragbench.standins import HashEmbedder
from ragbench.tune import chunk_stats, materialise_section

from .conftest import Connection

pytestmark = pytest.mark.db


def count(connection: Connection, strategy: str) -> int:
    row = connection.execute("SELECT count(*) FROM chunks WHERE strategy = %s", (strategy,)).fetchone()
    connection.rollback()
    assert row is not None
    return int(str(row[0]))


def hashes(connection: Connection, strategy: str) -> set[str]:
    rows = connection.execute("SELECT content_hash FROM chunks WHERE strategy = %s", (strategy,)).fetchall()
    connection.rollback()
    return {str(row[0]) for row in rows}


def test_the_chosen_size_becomes_the_section_strategy_without_embedding_again(
    connection: Connection, sample: ParsedDocument
) -> None:
    embedder = HashEmbedder()
    for size in (6, 40):
        ingest_document(
            connection, sample, "example.pdf", "sha", f"section_{size}", embedder, embedder, section_target=size
        )
    assert count(connection, "section") == 0

    copied = materialise_section(connection, 40)
    assert copied == count(connection, "section_40") == count(connection, "section")
    rows = connection.execute(
        "SELECT a.content_hash FROM chunks a JOIN chunks b USING (document_id, content_hash) "
        "WHERE a.strategy = 'section' AND b.strategy = 'section_40' AND a.embedding = b.embedding AND a.body = b.body"
    ).fetchall()
    connection.rollback()
    assert len(rows) == copied  # same text, same vectors

    # `make ingest` with the chosen size now finds everything in place.
    report = ingest_document(connection, sample, "example.pdf", "sha", "section", embedder, embedder, section_target=40)
    assert not report.changed

    # Choosing another size later replaces the rows.
    materialise_section(connection, 6)
    assert hashes(connection, "section") == hashes(connection, "section_6") != hashes(connection, "section_40")
    stats = chunk_stats(connection, "section")
    assert stats["chunks"] == count(connection, "section_6") and stats["max_tokens"] >= stats["median_tokens"]
