from __future__ import annotations

from itertools import pairwise
from pathlib import Path

from ragbench.parse import (
    ParsedDocument,
    build_document,
    clean,
    extract_lines,
    parse_pdf,
    read_outline,
    section_label,
    toc_pages,
)

from .conftest import sample_lines, write_sample_pdf


def block_texts(document: ParsedDocument, kind: str) -> list[str]:
    return [document.text[b.start : b.end] for b in document.blocks if b.kind == kind]


def test_clean_restores_line_end_hyphens_and_spaces() -> None:
    assert clean("  agent-python\ufffeminimal   template\u00a0x ") == "agent-python-minimal template x"


def test_toc_pages_run_to_the_next_outline_entry() -> None:
    _, outline = sample_lines()
    assert toc_pages(outline) == {2}


def test_headers_footers_and_contents_are_dropped(sample_document: ParsedDocument) -> None:
    text = sample_document.text
    assert "Table of Contents" not in text
    assert "........" not in text
    assert "Alpha details 3" not in text  # the footer
    assert text.count("Example Guide") == 1  # the cover title only, not the running header
    assert sample_document.stats["toc_pages_dropped"] == 1
    assert sample_document.stats["margin_lines_dropped"] == 6


def test_page_spans_map_text_back_to_pages(sample_document: ParsedDocument) -> None:
    pages = {page.number: page for page in sample_document.pages}
    assert pages[2].start == pages[2].end  # the contents page has no text
    page3 = sample_document.text[pages[3].start : pages[3].end]
    assert page3.startswith("Alpha\n\nAlpha is the first chapter.")
    assert page3.endswith("does not end")
    page4 = sample_document.text[pages[4].start : pages[4].end]
    assert page4.startswith("on the page where it started.")
    assert pages[1].end <= pages[3].start < pages[3].end <= pages[4].start
    offset = sample_document.text.index("InvokeWidget")
    assert sample_document.page_at(offset) == 4
    assert sample_document.page_range(pages[3].end - 5, pages[4].start + 5) == (3, 4)


def test_every_character_has_a_section_path(sample_document: ParsedDocument) -> None:
    sections = sample_document.sections
    assert sections[0].start == 0
    assert [section_label(s.path) for s in sections] == [
        "Example Guide",
        "Example Guide > Alpha",
        "Example Guide > Alpha > Alpha details",
        "Example Guide > Beta",
        "Example Guide > Beta > Beta empty heading",
        "Example Guide > Beta > Beta notes",
    ]
    for earlier, later in pairwise(sections):
        assert earlier.end <= later.start
        assert sample_document.text[earlier.end : later.start].strip() == ""  # only the blank line between blocks
    assert sections[-1].end == len(sample_document.text)
    offset = sample_document.text.index("Widgets per account")
    assert sample_document.section_at(offset).path == ("Example Guide", "Alpha", "Alpha details")
    assert sample_document.text[sections[1].start : sections[1].end].startswith("Alpha\n\nAlpha is the first")


def test_wrapped_lines_join_and_gaps_split_paragraphs(sample_document: ParsedDocument) -> None:
    paragraphs = block_texts(sample_document, "paragraph")
    assert "Alpha is the first chapter. It introduces the widgets and how they are counted." in paragraphs
    assert "A second paragraph about alpha follows here." in paragraphs


def test_a_paragraph_continues_across_a_page_break(sample_document: ParsedDocument) -> None:
    paragraphs = block_texts(sample_document, "paragraph")
    joined = "The table above lists the default quotas and this sentence does not end on the page where it started."
    assert joined in paragraphs


def test_list_items_are_separate_blocks(sample_document: ParsedDocument) -> None:
    assert block_texts(sample_document, "list_item") == [
        "• First item of the list, which is long enough to wrap onto a second line.",
        "• Second item.",
    ]


def test_code_block_keeps_lines_indentation_and_blank_lines(sample_document: ParsedDocument) -> None:
    assert block_texts(sample_document, "code") == ["widget create \\\n  --name demo\n\nwidget list"]


def test_table_runs_until_the_text_returns_to_the_margin(sample_document: ParsedDocument) -> None:
    assert block_texts(sample_document, "table") == ["Quota Value\nWidgets per account 100\nWidget name length 64"]
    assert "Limits" in block_texts(sample_document, "label")


def test_headings_are_blocks_and_start_sections(sample_document: ParsedDocument) -> None:
    assert block_texts(sample_document, "heading") == [
        "Alpha",
        "Alpha details",
        "Beta",
        "Beta empty heading",
        "Beta notes",
    ]
    starts = {section.start for section in sample_document.sections}
    for block in sample_document.blocks:
        if block.kind == "heading":
            assert block.start in starts
    assert sample_document.stats["headings"] == sample_document.stats["headings_matching_title"] == 5


def test_blocks_cover_the_text_without_overlap(sample_document: ParsedDocument) -> None:
    position = 0
    for block in sample_document.blocks:
        assert sample_document.text[position : block.start] in {"", "\n\n"}
        assert block.end > block.start
        position = block.end
    assert position == len(sample_document.text)


def test_an_outline_entry_without_a_line_below_it_moves_to_the_next_page() -> None:
    pages, outline = sample_lines()
    pages[2] = [item for item in pages[2] if "The table above" not in item.text]
    pages[3] = pages[3][2:]  # page 4 now starts with the "Beta" heading line
    outline[4] = type(outline[4])(level=0, title="Beta", page=3, top=40.0)  # below every line of page 3
    document = build_document("example", "Example Guide", pages, outline)
    beta = next(s for s in document.sections if s.path == ("Example Guide", "Beta"))
    assert document.text[beta.start : beta.end].startswith("Beta\n\nBeta is the second chapter.")
    assert document.page_at(beta.start) == 4


def test_real_pdf_round_trip(tmp_path: Path) -> None:
    """The two readers and the builder on a PDF written by fpdf2."""
    path = tmp_path / "sample.pdf"
    write_sample_pdf(path)

    pages = extract_lines(path)
    assert len(pages) == 3
    first = pages[1][0]
    assert first.text == "Example Guide" and first.size == 8.0 and first.y > 745
    code = next(item for item in pages[1] if item.text.startswith("widget create"))
    assert code.mono and code.size == 10.0 and abs(code.x - 44.0) < 0.5
    table_head = next(item for item in pages[1] if item.text.startswith("Quota"))
    assert table_head.bold and abs(table_head.x - 43.8) < 0.5

    outline = read_outline(path)
    assert [(entry.level, entry.title, entry.page) for entry in outline] == [
        (0, "Alpha", 2),
        (1, "Alpha details", 2),
        (0, "Beta", 3),
        (1, "Beta notes", 3),
    ]
    assert all(entry.top is not None for entry in outline)

    document = parse_pdf("sample", "Example Guide", path)
    assert [section_label(s.path) for s in document.sections] == [
        "Example Guide",
        "Example Guide > Alpha",
        "Example Guide > Alpha > Alpha details",
        "Example Guide > Beta",
        "Example Guide > Beta > Beta notes",
    ]
    assert document.stats["headings"] == document.stats["headings_matching_title"] == 4
    assert block_texts(document, "code") == ["widget create \\\n  --name demo"]
    assert block_texts(document, "table") == ["Quota Value\nWidgets per account 100\nWidget name length 64"]
    assert "Alpha is the first chapter. It introduces the widgets and how they are counted." in document.text
    assert document.text.count("Example Guide") == 1
    assert document.page_at(document.text.index("InvokeWidget")) == 3
    assert document.stats["pages"] == 3
