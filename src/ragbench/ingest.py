"""Parse, chunk, embed and store.

    python -m ragbench.ingest                         # both strategies, both documents
    python -m ragbench.ingest --strategy section_256 --section-target 256   # a tuning variant

Idempotent: a chunk is identified by (document, strategy, hash of span and text). A second
run finds every hash present and every embedding filled, and writes nothing.
Resumable: chunks are inserted first without a vector, then embedded in batches, one
commit per batch. A run that was interrupted continues with the rows whose vector is
still NULL.
"""

from __future__ import annotations

import argparse
import time
from dataclasses import dataclass

import psycopg

from ragbench.chunking import PAGE_WINDOW, SECTION, Chunk, page_window_chunks, section_chunks
from ragbench.config import load_settings
from ragbench.db import connect, migrate, vector_literal
from ragbench.models import Embedder, LlamaEmbedder, TokenCounter
from ragbench.parse import ParsedDocument, corpus_documents, file_sha256, load_document
from ragbench.tuned import load_tuned

EMBED_BATCH = 32
INSERT_BATCH = 500


class CachedCounter:
    """Remembers token counts by text, so a block is tokenized once however often it is asked for."""

    def __init__(self, inner: TokenCounter) -> None:
        self._inner = inner
        self._cache: dict[str, int] = {}

    def count(self, text: str) -> int:
        cached = self._cache.get(text)
        if cached is None:
            cached = self._inner.count(text)
            self._cache[text] = cached
        return cached


@dataclass
class IngestReport:
    document_id: str
    strategy: str
    pages: int
    chunks_total: int
    chunks_inserted: int
    chunks_deleted: int
    chunks_embedded: int
    tokens_embedded: int
    chunk_seconds: float
    embed_seconds: float

    @property
    def changed(self) -> bool:
        return bool(self.chunks_inserted or self.chunks_deleted or self.chunks_embedded)


def make_chunks(document: ParsedDocument, strategy: str, counter: TokenCounter, section_target: int) -> list[Chunk]:
    if strategy == PAGE_WINDOW:
        return page_window_chunks(document)
    if strategy == SECTION or strategy.startswith(f"{SECTION}_"):
        return section_chunks(document, counter.count, target_tokens=section_target, strategy=strategy)
    raise ValueError(f"unknown strategy: {strategy}")


def upsert_document(
    connection: psycopg.Connection[tuple[object, ...]], document: ParsedDocument, file_name: str, sha256: str
) -> None:
    with connection.cursor() as cursor:
        cursor.execute(
            """
            INSERT INTO documents (id, title, file_name, sha256, pages, chars, sections)
            VALUES (%s, %s, %s, %s, %s, %s, %s)
            ON CONFLICT (id) DO UPDATE
               SET title = EXCLUDED.title, file_name = EXCLUDED.file_name, sha256 = EXCLUDED.sha256,
                   pages = EXCLUDED.pages, chars = EXCLUDED.chars, sections = EXCLUDED.sections,
                   ingested_at = now()
             WHERE (documents.title, documents.file_name, documents.sha256, documents.pages, documents.chars,
                    documents.sections)
                   IS DISTINCT FROM
                   (EXCLUDED.title, EXCLUDED.file_name, EXCLUDED.sha256, EXCLUDED.pages, EXCLUDED.chars,
                    EXCLUDED.sections)
            """,
            (
                document.id,
                document.title,
                file_name,
                sha256,
                document.stats["pages"],
                document.stats["chars"],
                document.stats["sections"],
            ),
        )
    connection.commit()


def store_chunks(
    connection: psycopg.Connection[tuple[object, ...]],
    document_id: str,
    strategy: str,
    chunks: list[Chunk],
    counter: TokenCounter,
) -> tuple[int, int]:
    """Make the table hold exactly these chunks for (document, strategy). Returns (inserted, deleted)."""
    wanted = {chunk.content_hash: chunk for chunk in chunks}
    with connection.cursor() as cursor:
        cursor.execute(
            "SELECT content_hash FROM chunks WHERE document_id = %s AND strategy = %s", (document_id, strategy)
        )
        present = {str(row[0]) for row in cursor.fetchall()}
        stale = sorted(present - wanted.keys())
        missing = [chunk for digest, chunk in wanted.items() if digest not in present]
        for start in range(0, len(stale), INSERT_BATCH):
            cursor.execute(
                "DELETE FROM chunks WHERE document_id = %s AND strategy = %s AND content_hash = ANY(%s)",
                (document_id, strategy, stale[start : start + INSERT_BATCH]),
            )
        for start in range(0, len(missing), INSERT_BATCH):
            rows = [
                (
                    chunk.document_id,
                    chunk.strategy,
                    chunk.ordinal,
                    chunk.section_path,
                    chunk.page_start,
                    chunk.page_end,
                    chunk.char_start,
                    chunk.char_end,
                    chunk.header,
                    chunk.body,
                    counter.count(chunk.embedded_text),
                    chunk.content_hash,
                )
                for chunk in missing[start : start + INSERT_BATCH]
            ]
            cursor.executemany(
                """
                INSERT INTO chunks (document_id, strategy, ordinal, section_path, page_start, page_end,
                                    char_start, char_end, header, body, tokens, content_hash)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s)
                ON CONFLICT (document_id, strategy, content_hash) DO NOTHING
                """,
                rows,
            )
            connection.commit()
    connection.commit()
    return len(missing), len(stale)


def embed_missing(
    connection: psycopg.Connection[tuple[object, ...]],
    document_id: str,
    strategy: str,
    embedder: Embedder,
    batch_size: int = EMBED_BATCH,
    progress: bool = False,
) -> tuple[int, int]:
    """Embed every chunk of (document, strategy) that has no vector yet. Returns (chunks, tokens)."""
    done = 0
    tokens = 0
    started = time.perf_counter()
    while True:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                SELECT id, header, body, tokens FROM chunks
                WHERE document_id = %s AND strategy = %s AND embedding IS NULL
                ORDER BY id LIMIT %s
                """,
                (document_id, strategy, batch_size),
            )
            rows = cursor.fetchall()
            if not rows:
                break
            texts = [f"{row[1]}\n{row[2]}" if row[1] else str(row[2]) for row in rows]
            vectors = embedder.embed(texts)
            cursor.executemany(
                "UPDATE chunks SET embedding = %s::vector WHERE id = %s",
                [(vector_literal(vector), row[0]) for vector, row in zip(vectors, rows, strict=True)],
            )
        connection.commit()
        done += len(rows)
        tokens += sum(int(str(row[3])) for row in rows)
        if progress and done % (batch_size * 25) == 0:
            rate = done / (time.perf_counter() - started)
            print(f"  {document_id} {strategy}: {done:,} chunks embedded ({rate:.0f} chunks/s)", flush=True)
    return done, tokens


def ingest_document(
    connection: psycopg.Connection[tuple[object, ...]],
    document: ParsedDocument,
    file_name: str,
    sha256: str,
    strategy: str,
    embedder: Embedder,
    counter: TokenCounter,
    section_target: int = 384,
    progress: bool = False,
    embed_batch: int = EMBED_BATCH,
) -> IngestReport:
    upsert_document(connection, document, file_name, sha256)
    started = time.perf_counter()
    chunks = make_chunks(document, strategy, counter, section_target)
    inserted, deleted = store_chunks(connection, document.id, strategy, chunks, counter)
    chunk_seconds = time.perf_counter() - started
    started = time.perf_counter()
    embedded, tokens = embed_missing(connection, document.id, strategy, embedder, embed_batch, progress)
    embed_seconds = time.perf_counter() - started
    report = IngestReport(
        document_id=document.id,
        strategy=strategy,
        pages=document.stats["pages"],
        chunks_total=len(chunks),
        chunks_inserted=inserted,
        chunks_deleted=deleted,
        chunks_embedded=embedded,
        tokens_embedded=tokens,
        chunk_seconds=chunk_seconds,
        embed_seconds=embed_seconds,
    )
    if report.changed:
        with connection.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO ingest_runs (document_id, strategy, pages, chunks_inserted, chunks_deleted,
                                         chunks_embedded, tokens_embedded, chunk_seconds, embed_seconds)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    document.id,
                    strategy,
                    report.pages,
                    inserted,
                    deleted,
                    embedded,
                    tokens,
                    chunk_seconds,
                    embed_seconds,
                ),
            )
        connection.commit()
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--strategy", action="append", help="strategy to ingest (default: page_window and section)")
    parser.add_argument("--section-target", type=int, help="target tokens per section chunk (default: the tuned value)")
    arguments = parser.parse_args()
    strategies = arguments.strategy or [PAGE_WINDOW, SECTION]

    settings = load_settings()
    section_target = arguments.section_target or load_tuned().section_target_tokens
    embedder = LlamaEmbedder(settings.embed_url)
    counter = CachedCounter(embedder)
    with connect(settings.database_url) as connection:
        migrate(connection)
        total_embedded = 0
        total_seconds = 0.0
        for corpus_document in corpus_documents(settings):
            sha256 = file_sha256(settings.corpus_dir / corpus_document.file_name)
            if sha256 != corpus_document.sha256:
                print(
                    f"{corpus_document.id}: note: this PDF is not the measured snapshot of "
                    f"{corpus_document.downloaded} (see manifests/corpus.json)"
                )
            started = time.perf_counter()
            parsed = load_document(settings, corpus_document, sha256)
            print(
                f"{parsed.id}: parsed {parsed.stats['pages']:,} pages, {parsed.stats['chars']:,} characters, "
                f"{parsed.stats['sections']:,} sections in {time.perf_counter() - started:.1f} s"
            )
            for strategy in strategies:
                report = ingest_document(
                    connection,
                    parsed,
                    corpus_document.file_name,
                    sha256,
                    strategy,
                    embedder,
                    counter,
                    section_target=section_target,
                    progress=True,
                )
                total_embedded += report.chunks_embedded
                total_seconds += report.embed_seconds
                rate = report.chunks_embedded / report.embed_seconds if report.chunks_embedded else 0.0
                print(
                    f"{parsed.id} {strategy}: {report.chunks_total:,} chunks; inserted {report.chunks_inserted:,}, "
                    f"deleted {report.chunks_deleted:,}, embedded {report.chunks_embedded:,} "
                    f"({report.tokens_embedded:,} tokens) in {report.embed_seconds:.1f} s"
                    + (f", {rate:.1f} chunks/s" if report.chunks_embedded else "")
                )
        with connection.cursor() as cursor:
            cursor.execute("ANALYZE chunks")
        connection.commit()
    if total_embedded:
        rate = total_embedded / total_seconds
        print(f"ingest: embedded {total_embedded:,} chunks in {total_seconds:.1f} s ({rate:.1f} chunks/s)")
    else:
        print("ingest: nothing to do, every chunk is already stored and embedded")


if __name__ == "__main__":
    main()
