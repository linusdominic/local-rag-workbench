from __future__ import annotations

from itertools import pairwise

import pytest

from ragbench.chunking import Chunk, page_window_chunks, section_chunks
from ragbench.parse import Line, OutlineEntry, ParsedDocument, build_document

from .conftest import BODY_X, CODE_X, line


def words(text: str) -> int:
    return len(text.split())


def long_document(pages: int = 3, words_per_page: int = 400) -> ParsedDocument:
    """Pages of numbered words, ten per line, one paragraph per page."""
    all_pages: list[list[Line]] = []
    for page in range(1, pages + 1):
        lines = []
        for row in range(words_per_page // 10):
            text = " ".join(f"p{page}w{row * 10 + i}" for i in range(10))
            lines.append(line(page, 720.0 - 14.0 * row, text, x=BODY_X))
        all_pages.append(lines)
    return build_document("long", "Long Guide", all_pages, [])


def assert_spans_are_exact(document: ParsedDocument, chunks: list[Chunk]) -> None:
    for chunk in chunks:
        assert chunk.body == document.text[chunk.char_start : chunk.char_end]
        assert chunk.body == chunk.body.strip()
        assert chunk.char_end > chunk.char_start


# --- page_window ----------------------------------------------------------------------


def test_page_window_size_overlap_and_coverage() -> None:
    document = long_document(pages=2, words_per_page=400)
    chunks = page_window_chunks(document)
    assert_spans_are_exact(document, chunks)
    by_page: dict[int, list[Chunk]] = {}
    for chunk in chunks:
        assert chunk.page_start == chunk.page_end  # never crosses a page
        by_page.setdefault(chunk.page_start, []).append(chunk)
    for page_number, page_chunks in by_page.items():
        counts = [words(chunk.body) for chunk in page_chunks]
        assert counts == [180, 180, 120]  # 400 words: starts at 0, 140, 280
        for earlier, later in pairwise(page_chunks):
            assert earlier.body.split()[-40:] == later.body.split()[:40]  # 40 words of overlap
        page = document.pages[page_number - 1]
        assert page_chunks[0].char_start == page.start
        assert page_chunks[-1].char_end == page.end
        covered = set()
        for chunk in page_chunks:
            covered.update(chunk.body.split())
        assert covered == set(document.text[page.start : page.end].split())


def test_page_window_short_page_is_one_chunk_and_has_no_header() -> None:
    document = long_document(pages=1, words_per_page=50)
    chunks = page_window_chunks(document)
    assert len(chunks) == 1
    assert words(chunks[0].body) == 50
    assert chunks[0].header == "" and chunks[0].section_path == ""
    assert chunks[0].embedded_text == chunks[0].body


def test_page_window_exact_multiple_does_not_emit_an_overlap_only_chunk() -> None:
    document = long_document(pages=1, words_per_page=180)
    assert len(page_window_chunks(document)) == 1
    document = long_document(pages=1, words_per_page=320)  # 0..180 and 140..320
    assert [words(c.body) for c in page_window_chunks(document)] == [180, 180]


def test_page_window_rejects_an_overlap_as_large_as_the_window() -> None:
    with pytest.raises(ValueError, match="overlap"):
        page_window_chunks(long_document(pages=1), window=10, overlap=10)


def test_page_window_on_the_sample_never_crosses_a_page(sample_document: ParsedDocument) -> None:
    chunks = page_window_chunks(sample_document, window=20, overlap=5)
    assert_spans_are_exact(sample_document, chunks)
    assert {chunk.page_start for chunk in chunks} == {1, 3, 4}
    for chunk in chunks:
        page = sample_document.pages[chunk.page_start - 1]
        assert page.start <= chunk.char_start and chunk.char_end <= page.end
    assert [chunk.ordinal for chunk in chunks] == list(range(len(chunks)))


# --- section --------------------------------------------------------------------------


def test_section_chunks_never_cross_a_section(sample_document: ParsedDocument) -> None:
    chunks = section_chunks(sample_document, words, target_tokens=1000)
    assert_spans_are_exact(sample_document, chunks)
    for chunk in chunks:
        section = sample_document.section_at(chunk.char_start)
        assert section.start <= chunk.char_start and chunk.char_end <= section.end
        assert chunk.section_path == " > ".join(section.path)
        assert chunk.header == chunk.section_path
        assert chunk.embedded_text == f"{chunk.header}\n{chunk.body}"
    assert [chunk.section_path for chunk in chunks] == [
        "Example Guide",
        "Example Guide > Alpha",
        "Example Guide > Alpha > Alpha details",
        "Example Guide > Beta",
        "Example Guide > Beta > Beta notes",
    ]


def test_a_heading_with_nothing_under_it_makes_no_chunk(sample_document: ParsedDocument) -> None:
    chunks = section_chunks(sample_document, words, target_tokens=1000)
    assert all("Beta empty heading" not in chunk.section_path for chunk in chunks)
    assert all(chunk.body != "Beta empty heading" for chunk in chunks)


def test_section_chunks_cover_every_section_that_has_text(sample_document: ParsedDocument) -> None:
    chunks = section_chunks(sample_document, words, target_tokens=12)
    assert_spans_are_exact(sample_document, chunks)
    covered = [False] * len(sample_document.text)
    for chunk in chunks:
        for index in range(chunk.char_start, chunk.char_end):
            assert not covered[index]  # no overlap between section chunks
            covered[index] = True
    for block in sample_document.blocks:
        if sample_document.text[block.start : block.end] == "Beta empty heading":
            continue
        assert all(covered[block.start : block.end])


def test_section_chunks_split_on_block_boundaries_toward_the_target(sample_document: ParsedDocument) -> None:
    chunks = section_chunks(sample_document, words, target_tokens=12)
    block_starts = {block.start for block in sample_document.blocks}
    block_ends = {block.end for block in sample_document.blocks}
    for chunk in chunks:
        assert chunk.char_start in block_starts
        assert chunk.char_end in block_ends
    details = [c for c in chunks if c.section_path.endswith("Alpha details")]
    assert len(details) > 1


def test_code_and_tables_stay_whole_when_they_fit(sample_document: ParsedDocument) -> None:
    chunks = section_chunks(sample_document, words, target_tokens=6, max_tokens=40)
    code = "widget create \\\n  --name demo\n\nwidget list"
    table = "Quota Value\nWidgets per account 100\nWidget name length 64"
    assert sum(1 for chunk in chunks if code in chunk.body) == 1
    assert sum(1 for chunk in chunks if table in chunk.body) == 1


def test_a_heading_or_label_is_not_left_at_the_end_of_a_chunk(sample_document: ParsedDocument) -> None:
    for target in (4, 6, 8, 12, 20):
        chunks = section_chunks(sample_document, words, target_tokens=target, max_tokens=40)
        for chunk in chunks:
            assert not chunk.body.endswith("\n\nLimits")
            assert chunk.body != "Limits"
            assert chunk.body != "Alpha details"
        table_chunk = next(chunk for chunk in chunks if "Quota Value" in chunk.body)
        assert table_chunk.body.startswith("Limits\n\nQuota Value")


def oversized_document() -> ParsedDocument:
    code = [line(1, 700.0 - 15.0 * row, f"line{row} = value{row}", x=CODE_X, size=10.0, mono=True) for row in range(30)]
    prose = " ".join(f"Sentence number {i} has six words." for i in range(20))
    pages = [
        [line(1, 730.0, "Big", size=20.0, bold=True), *code],
        [line(2, 730.0, prose)],
    ]
    outline = [OutlineEntry(level=0, title="Big", page=1, top=760.0)]
    return build_document("big", "Big Guide", pages, outline)


def test_an_oversized_code_block_is_split_between_lines() -> None:
    document = oversized_document()
    chunks = section_chunks(document, words, target_tokens=20, max_tokens=30)
    assert_spans_are_exact(document, chunks)
    code_chunks = [chunk for chunk in chunks if "line0 = value0" in chunk.body or chunk.body.startswith("line")]
    assert len(code_chunks) > 1
    for chunk in chunks:
        assert words(chunk.body) <= 30 + 1  # the cap, plus the heading that is kept with the first piece
        for row in chunk.body.split("\n"):
            if row.startswith("line"):
                assert row.count("=") == 1 and row.split(" = ")[1].startswith("value")  # no line is cut in half
    rebuilt = [row for chunk in chunks for row in chunk.body.split("\n") if row.startswith("line")]
    assert rebuilt == [f"line{row} = value{row}" for row in range(30)]


def test_an_oversized_paragraph_is_split_between_sentences() -> None:
    document = oversized_document()
    chunks = section_chunks(document, words, target_tokens=20, max_tokens=30)
    prose = [chunk for chunk in chunks if chunk.body.startswith("Sentence")]
    assert len(prose) > 1
    for chunk in prose:
        assert chunk.body.endswith(".")
        assert words(chunk.body) <= 30
    assert sum(chunk.body.count("Sentence number") for chunk in prose) == 20


def test_a_single_line_longer_than_the_cap_is_split_between_words() -> None:
    text = " ".join(f"w{i}" for i in range(100))
    document = build_document("one", "One", [[line(1, 700.0, text)]], [])
    chunks = section_chunks(document, words, target_tokens=10, max_tokens=25)
    assert_spans_are_exact(document, chunks)
    assert [words(chunk.body) for chunk in chunks] == [25, 25, 25, 25]
    assert " ".join(chunk.body for chunk in chunks) == text


def test_a_sliver_at_the_end_of_a_section_joins_the_previous_chunk() -> None:
    lines = [line(1, 700.0, " ".join(f"a{i}" for i in range(10))), line(1, 660.0, "tail words")]
    document = build_document("tail", "Tail", [lines], [])
    chunks = section_chunks(
        document, words, target_tokens=9, max_tokens=20
    )  # 2 is not below 9 // 4: the tail stays apart
    assert [words(chunk.body) for chunk in chunks] == [10, 2]
    chunks = section_chunks(document, words, target_tokens=12, max_tokens=20)  # 2 words < 12 // 4: joined
    assert len(chunks) == 1 and chunks[0].body.endswith("tail words")


def test_content_hash_depends_on_span_and_text(sample_document: ParsedDocument) -> None:
    chunks = section_chunks(sample_document, words, target_tokens=12)
    assert len({chunk.content_hash for chunk in chunks}) == len(chunks)
    again = section_chunks(sample_document, words, target_tokens=12)
    assert [chunk.content_hash for chunk in chunks] == [chunk.content_hash for chunk in again]


def test_target_above_cap_is_rejected(sample_document: ParsedDocument) -> None:
    with pytest.raises(ValueError, match="cap"):
        section_chunks(sample_document, words, target_tokens=50, max_tokens=40)
