from __future__ import annotations

import pytest

from ragbench.chunking import PAGE_WINDOW, SECTION
from ragbench.ingest import embed_missing, ingest_document
from ragbench.parse import ParsedDocument, build_document
from ragbench.standins import HashEmbedder
from tests.unit.conftest import line, sample_lines

from .conftest import Connection

pytestmark = pytest.mark.db


def snapshot(connection: Connection) -> list[tuple[object, ...]]:
    rows = connection.execute(
        "SELECT id, document_id, strategy, ordinal, content_hash, embedding::text FROM chunks ORDER BY id"
    ).fetchall()
    connection.rollback()
    return rows


def scalar(connection: Connection, query: str) -> int:
    row = connection.execute(query).fetchone()
    connection.rollback()
    assert row is not None
    return int(str(row[0]))


def ingest(connection: Connection, document: ParsedDocument, strategy: str, target: int = 12):  # type: ignore[no-untyped-def]
    embedder = HashEmbedder()
    return ingest_document(
        connection, document, "example.pdf", "sha", strategy, embedder, embedder, section_target=target
    )


def test_ingest_stores_both_strategies_side_by_side(connection: Connection, sample: ParsedDocument) -> None:
    windows = ingest(connection, sample, PAGE_WINDOW)
    sections = ingest(connection, sample, SECTION)
    assert windows.chunks_inserted == windows.chunks_embedded == windows.chunks_total > 0
    assert sections.chunks_inserted == sections.chunks_embedded == sections.chunks_total > 0
    assert scalar(connection, "SELECT count(*) FROM chunks WHERE embedding IS NULL") == 0
    assert scalar(connection, "SELECT count(*) FROM chunks") == windows.chunks_total + sections.chunks_total
    rows = connection.execute(
        "SELECT strategy, header, body, char_start, char_end, page_start, page_end, section_path FROM chunks"
    ).fetchall()
    for strategy, header, body, start, end, page_start, page_end, path in rows:
        assert body == sample.text[int(str(start)) : int(str(end))]  # the stored span is exact
        assert (page_start, page_end) == sample.page_range(int(str(start)), int(str(end)))
        if strategy == PAGE_WINDOW:
            assert header == "" and path == ""
        else:
            assert header == path and str(path).startswith("Example Guide")
    document = connection.execute("SELECT title, pages, chars, sections FROM documents WHERE id = 'example'").fetchone()
    assert document == ("Example Guide", 4, len(sample.text), len(sample.sections))


def test_running_ingest_again_changes_nothing(connection: Connection, sample: ParsedDocument) -> None:
    for strategy in (PAGE_WINDOW, SECTION):
        ingest(connection, sample, strategy)
    before = snapshot(connection)
    runs_before = scalar(connection, "SELECT count(*) FROM ingest_runs")
    stamp_before = connection.execute("SELECT ingested_at FROM documents").fetchone()
    for strategy in (PAGE_WINDOW, SECTION):
        report = ingest(connection, sample, strategy)
        assert not report.changed
        assert (report.chunks_inserted, report.chunks_deleted, report.chunks_embedded) == (0, 0, 0)
    assert snapshot(connection) == before  # same ids, same hashes, same vectors
    assert scalar(connection, "SELECT count(*) FROM ingest_runs") == runs_before
    assert connection.execute("SELECT ingested_at FROM documents").fetchone() == stamp_before


class FailsAfter(HashEmbedder):
    def __init__(self, batches: int) -> None:
        self.left = batches

    def embed(self, texts: list[str]) -> list[list[float]]:
        if self.left == 0:
            raise RuntimeError("the embedding server went away")
        self.left -= 1
        return super().embed(texts)


def test_an_interrupted_ingest_resumes_where_it_stopped(connection: Connection, sample: ParsedDocument) -> None:
    flaky = FailsAfter(batches=1)
    with pytest.raises(RuntimeError, match="went away"):
        ingest_document(
            connection, sample, "example.pdf", "sha", SECTION, flaky, flaky, section_target=6, embed_batch=2
        )
    connection.rollback()
    total = scalar(connection, "SELECT count(*) FROM chunks")
    assert total > 0
    # Nothing was embedded in a batch that failed, and nothing is lost: the rows wait with a NULL vector.
    missing = scalar(connection, "SELECT count(*) FROM chunks WHERE embedding IS NULL")
    assert 0 < missing <= total
    embedded, _ = embed_missing(connection, "example", SECTION, HashEmbedder(), batch_size=2)
    assert embedded == missing
    assert scalar(connection, "SELECT count(*) FROM chunks WHERE embedding IS NULL") == 0
    report = ingest(connection, sample, SECTION, target=6)
    assert not report.changed


def test_embedding_commits_batch_by_batch(connection: Connection, sample: ParsedDocument) -> None:
    ingest(connection, sample, SECTION, target=6)
    connection.execute("UPDATE chunks SET embedding = NULL")
    connection.commit()
    total = scalar(connection, "SELECT count(*) FROM chunks")
    flaky = FailsAfter(batches=2)
    with pytest.raises(RuntimeError):
        embed_missing(connection, "example", SECTION, flaky, batch_size=2)
    connection.rollback()
    assert scalar(connection, "SELECT count(*) FROM chunks WHERE embedding IS NOT NULL") == 4  # two batches of two
    assert total > 4


def test_a_changed_document_replaces_only_the_chunks_that_changed(
    connection: Connection, sample: ParsedDocument
) -> None:
    ingest(connection, sample, SECTION)
    before = {str(row[4]): row[0] for row in snapshot(connection)}
    pages, outline = sample_lines()
    position = next(i for i, item in enumerate(pages[3]) if item.text == "Beta is the second chapter.")
    pages[3][position] = line(4, 660.0, "Beta is the second chapter, reworded overnight.")
    changed = build_document("example", "Example Guide", pages, outline)
    report = ingest(connection, changed, SECTION)
    after = {str(row[4]): row[0] for row in snapshot(connection)}
    assert report.chunks_inserted >= 1 and report.chunks_deleted >= 1
    assert report.chunks_embedded == report.chunks_inserted
    kept = set(before) & set(after)
    assert kept and all(before[digest] == after[digest] for digest in kept)  # untouched rows keep their id
    assert scalar(connection, "SELECT count(*) FROM chunks WHERE embedding IS NULL") == 0
    assert scalar(connection, "SELECT count(*) FROM chunks WHERE body LIKE '%overnight%'") == 1
