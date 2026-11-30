"""PDF to one normalised text per document, with page offsets, blocks and section spans.

Two libraries, both permissively licensed:

    pypdfium2  text of each page, and for the first character of every line its baseline,
               left edge, font size and font name (PDFium's text API)
    pypdf      the outline (bookmarks): title, level, target page and the y coordinate
               of the target on that page

The work is split so that everything after the two readers is a pure function of their
output (`build_document`) and can be tested without a PDF.

What the parser does with the layout of these guides (Apache FOP output, one text
column, body text at 12 pt, running header and footer at 8 pt):

- drops the running header and footer: 8 pt lines in the top or bottom margin;
- drops the table of contents: the pages from the outline entry "Table of Contents" up
  to the page of the next entry;
- places every outline entry on a line: the first line on the target page whose
  baseline is below the entry's y coordinate. That line starts a section, and the text
  from there to the next such line belongs to the entry's path of titles;
- groups lines into blocks: headings, paragraphs, list items, code blocks (10 pt
  monospace lines, indentation rebuilt from the left edge) and tables (a bold line at
  the table cell indent starts one; it runs until a line returns to the body margin);
- joins a paragraph's lines with spaces, keeps the lines of code and tables, and
  separates blocks with a blank line.

Offsets: `text[page.start:page.end]` is the text that came from a page, and
`text[section.start:section.end]` the text of a section. Both are exact because every
line records where it landed.
"""

from __future__ import annotations

import ctypes
import hashlib
import json
import re
import sys
import unicodedata
from bisect import bisect_right
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from ragbench.config import Settings, load_settings

PARSER_VERSION = 3

# Layout constants of the two guides, in PDF points. Measured on the snapshot in manifests/corpus.json.
MARGIN_FONT_SIZE = 8.5  # the running header and footer are 8 pt
HEADER_ABOVE_Y = 745.0
FOOTER_BELOW_Y = 60.0
CODE_FONT_SIZE = 10.5  # code blocks are 10 pt monospace; inline code is 12 pt
CODE_LINE_HEIGHT = 15.0
CODE_MAX_GAP = 46.0  # up to two blank lines inside one code block
TABLE_CELL_MIN_X = 43.5  # table cells start 7.8 pt right of the body margin (36.0)
TABLE_HEADER_MAX_X = 44.5
TABLE_NESTED_CODE_MIN_X = 47.0  # a body-level code block starts at 44.0; code in a cell sits further right
PARAGRAPH_GAP_FACTOR = 1.7  # wrapped lines are 1.5 x the font size apart, new paragraphs 1.8 x or more

BLOCK_KINDS = ("heading", "label", "paragraph", "list_item", "code", "table")
_LIST_START = re.compile(r"^(?:[•◦▪\u2013]|\d{1,3}\.|[a-z]\.)\s")
_SPACES = re.compile(r"[ \t\u00a0]+")
_TERMINAL = (".", ":", "!", "?", ";")


@dataclass(frozen=True)
class Line:
    """One line of text as PDFium reports it, with the geometry of its first character."""

    page: int  # 1-based page number in the PDF
    x: float
    y: float  # baseline of the first character
    y_end: float  # baseline of the last character (lower when PDFium joined two lines at a hyphen)
    size: float
    mono: bool
    bold: bool
    text: str


@dataclass(frozen=True)
class OutlineEntry:
    level: int
    title: str
    page: int  # 1-based
    top: float | None


@dataclass(frozen=True)
class PageSpan:
    number: int
    start: int
    end: int


@dataclass(frozen=True)
class Block:
    kind: str
    start: int
    end: int


@dataclass(frozen=True)
class Section:
    path: tuple[str, ...]
    start: int
    end: int


@dataclass
class ParsedDocument:
    id: str
    title: str
    text: str
    pages: list[PageSpan]
    blocks: list[Block]
    sections: list[Section]
    stats: dict[str, int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._section_starts = [section.start for section in self.sections]
        self._text_pages = [page for page in self.pages if page.end > page.start]
        self._page_starts = [page.start for page in self._text_pages]

    def section_at(self, offset: int) -> Section:
        return self.sections[max(0, bisect_right(self._section_starts, offset) - 1)]

    def page_at(self, offset: int) -> int:
        """Number of the page that the character at `offset` came from."""
        if not self._text_pages:
            return 1
        return self._text_pages[max(0, bisect_right(self._page_starts, offset) - 1)].number

    def page_range(self, start: int, end: int) -> tuple[int, int]:
        return self.page_at(start), self.page_at(max(start, end - 1))

    def find_all(self, quote: str) -> list[int]:
        found = []
        position = self.text.find(quote)
        while position != -1:
            found.append(position)
            position = self.text.find(quote, position + 1)
        return found


def section_label(path: tuple[str, ...]) -> str:
    return " > ".join(path)


# --- readers ------------------------------------------------------------------------


def extract_lines(pdf_path: Path) -> list[list[Line]]:
    """Lines of every page, in PDFium's reading order."""
    import pypdfium2 as pdfium
    import pypdfium2.raw as raw

    document = pdfium.PdfDocument(str(pdf_path))
    x = ctypes.c_double()
    y = ctypes.c_double()
    x_end = ctypes.c_double()
    y_end = ctypes.c_double()
    name = ctypes.create_string_buffer(256)
    flags = ctypes.c_int()
    pages: list[list[Line]] = []
    try:
        for index in range(len(document)):
            page = document[index]
            text_page = page.get_textpage()
            text = text_page.get_text_range()
            lines: list[Line] = []
            position = 0
            for raw_line in text.split("\r\n"):
                stripped = raw_line.strip()
                if stripped:
                    first = position + (len(raw_line) - len(raw_line.lstrip()))
                    last = position + len(raw_line.rstrip()) - 1
                    raw.FPDFText_GetCharOrigin(text_page, first, x, y)
                    raw.FPDFText_GetCharOrigin(text_page, last, x_end, y_end)
                    size = float(raw.FPDFText_GetFontSize(text_page, first))
                    raw.FPDFText_GetFontInfo(text_page, first, name, 256, flags)
                    font = name.value.decode("utf-8", "replace")
                    lines.append(
                        Line(
                            page=index + 1,
                            x=round(x.value, 1),
                            y=round(y.value, 1),
                            y_end=round(y_end.value, 1),
                            size=round(size, 1),
                            mono="Mono" in font or "Courier" in font,
                            bold="Bold" in font,
                            text=raw_line,
                        )
                    )
                position += len(raw_line) + 2
            pages.append(lines)
            text_page.close()
            page.close()
    finally:
        document.close()
    return pages


def read_outline(pdf_path: Path) -> list[OutlineEntry]:
    """The bookmarks in document order, flattened, with their nesting level."""
    from pypdf import PdfReader
    from pypdf.generic import Destination

    reader = PdfReader(str(pdf_path))
    entries: list[OutlineEntry] = []

    def walk(items: list[Any], level: int) -> None:
        for item in items:
            if isinstance(item, list):
                walk(item, level + 1)
            elif isinstance(item, Destination):
                page_index = reader.get_destination_page_number(item)
                if page_index is None or page_index < 0:
                    continue
                top = item.top
                entries.append(
                    OutlineEntry(
                        level=level,
                        title=str(item.title),
                        page=page_index + 1,
                        top=float(top) if top is not None else None,
                    )
                )

    walk(list(reader.outline), 0)
    return entries


# --- pure construction ---------------------------------------------------------------


def clean(text: str) -> str:
    """Normalise one line: PDFium's line-end hyphen marker back to a hyphen, NFC, single spaces."""
    text = unicodedata.normalize("NFC", text.replace("\ufffe", "-"))
    return _SPACES.sub(" ", text).strip()


def is_margin(line: Line) -> bool:
    return line.size <= MARGIN_FONT_SIZE and (line.y >= HEADER_ABOVE_Y or line.y <= FOOTER_BELOW_Y)


def toc_pages(outline: list[OutlineEntry]) -> set[int]:
    """Pages of the table of contents: from its outline entry to the page of the next entry."""
    pages: set[int] = set()
    for position, entry in enumerate(outline):
        if entry.title.strip().lower() == "table of contents":
            following = [later.page for later in outline[position + 1 :] if later.page > entry.page]
            end = min(following) if following else entry.page + 1
            pages.update(range(entry.page, end))
    return pages


@dataclass
class _Heading:
    path: tuple[str, ...]
    matched: bool


def _outline_paths(outline: list[OutlineEntry], root: str) -> list[tuple[OutlineEntry, tuple[str, ...]]]:
    """Each entry with its path of titles from the document title down. Repeated neighbours collapse."""
    stack: list[str] = []
    result = []
    for entry in outline:
        del stack[entry.level :]
        stack.append(clean(entry.title))
        path = [root]
        for title in stack:
            if title and title != path[-1]:
                path.append(title)
        result.append((entry, tuple(path)))
    return result


def _locate_headings(
    kept: list[Line], outline: list[OutlineEntry], root: str, skipped_pages: set[int]
) -> tuple[dict[int, _Heading], int]:
    """Map index-in-kept -> heading for every outline entry that can be placed on a line."""
    first_of_page: dict[int, int] = {}
    for index, line in enumerate(kept):
        first_of_page.setdefault(line.page, index)
    page_numbers = sorted(first_of_page)
    headings: dict[int, _Heading] = {}
    unplaced = 0
    for entry, path in _outline_paths(outline, root):
        if entry.page in skipped_pages or entry.title.strip().lower() == "table of contents":
            continue
        if entry.level == 0 and entry.page == 1:
            continue  # the cover: its text stays under the document title
        target: int | None = None
        if entry.page in first_of_page:
            index = first_of_page[entry.page]
            while index < len(kept) and kept[index].page == entry.page:
                if entry.top is None or kept[index].y < entry.top:
                    target = index
                    break
                index += 1
        if target is None:
            later = [number for number in page_numbers if number > entry.page]
            if later:
                target = first_of_page[later[0]]
        if target is None:
            unplaced += 1
            continue
        title = clean(entry.title).lower()
        line_text = clean(kept[target].text).lower()
        matched = bool(line_text) and (line_text.startswith(title) or title.startswith(line_text))
        # Several entries can land on one line (a chapter and its first section). The last one is the deepest.
        headings[target] = _Heading(path=path, matched=matched)
    return headings, unplaced


class _Builder:
    def __init__(self) -> None:
        self.parts: list[str] = []
        self.length = 0
        self.blocks: list[Block] = []
        self.page_first: dict[int, int] = {}
        self.page_last: dict[int, int] = {}
        self.kind: str | None = None
        self.block_start = 0
        self.block_lines: list[Line] = []
        self.line_starts: list[int] = []

    def _append(self, text: str) -> None:
        self.parts.append(text)
        self.length += len(text)

    def open(self, kind: str) -> None:
        self.close()
        if self.length:
            self._append("\n\n")
        self.kind = kind
        self.block_start = self.length
        self.block_lines = []
        self.line_starts = []

    def add(self, line: Line, text: str, separator: str) -> None:
        if self.block_lines:
            self._append(separator)
        start = self.length
        self._append(text)
        self.block_lines.append(line)
        self.line_starts.append(start)
        self.page_first.setdefault(line.page, start)
        self.page_last[line.page] = self.length

    def close(self) -> None:
        if self.kind is None:
            return
        kind = self.kind
        if kind == "paragraph" and len(self.block_lines) == 1:
            only = self.block_lines[0]
            text = clean(only.text)
            if only.bold and len(text) <= 80 and not text.endswith("."):
                kind = "label"
        if self.length > self.block_start:
            self.blocks.append(Block(kind=kind, start=self.block_start, end=self.length))
        self.kind = None
        self.block_lines = []

    @property
    def last_line(self) -> Line | None:
        return self.block_lines[-1] if self.block_lines else None

    def text(self) -> str:
        return "".join(self.parts)


def _code_text(line: Line, left: float) -> str:
    """A code line with its indentation rebuilt from where its first character sits."""
    width = 0.6 * line.size
    indent = max(0, round((line.x - left) / width))
    body = unicodedata.normalize("NFC", line.text.replace("\ufffe", "-")).strip()
    return " " * indent + body


def build_document(doc_id: str, title: str, pages: list[list[Line]], outline: list[OutlineEntry]) -> ParsedDocument:
    """Turn the two readers' output into the normalised text and its spans."""
    skipped = toc_pages(outline)
    kept: list[Line] = []
    dropped_margin = 0
    for number, lines in enumerate(pages, start=1):
        for line in lines:
            if is_margin(line):
                dropped_margin += 1
            elif number not in skipped and clean(line.text):
                kept.append(line)
    headings, unplaced = _locate_headings(kept, outline, title, skipped)

    builder = _Builder()
    section_starts: list[tuple[int, tuple[str, ...]]] = []
    code_left = 0.0
    heading_size = 0.0
    for index, line in enumerate(kept):
        previous = builder.last_line
        same_page = previous is not None and previous.page == line.page
        gap = previous.y_end - line.y if previous is not None and same_page else None
        text = clean(line.text)
        is_code = line.mono and line.size <= CODE_FONT_SIZE

        if index in headings:
            builder.open("heading")
            section_starts.append((builder.length, headings[index].path))
            builder.add(line, text, " ")
            heading_size = line.size
            continue
        if (
            builder.kind == "heading"
            and same_page
            and line.bold
            and line.size == heading_size
            and gap is not None
            and 0 < gap <= PARAGRAPH_GAP_FACTOR * line.size
        ):
            builder.add(line, text, " ")  # a heading that wraps onto a second line
            continue

        if is_code:
            run = _run(kept, index, lambda item: item.mono and item.size <= CODE_FONT_SIZE)
            run_left = min(item.x for item in run)
            if builder.kind == "table" and run_left >= TABLE_NESTED_CODE_MIN_X:
                builder.add(line, text, "\n")  # code inside a table cell stays with its table
                continue
            continues = builder.kind == "code" and (
                (gap is not None and 0 < gap <= CODE_MAX_GAP) or (previous is not None and not same_page)
            )
            if not continues:
                builder.open("code")
                code_left = run_left
                builder.add(line, _code_text(line, code_left), "\n")
            else:
                blank = max(0, round(gap / CODE_LINE_HEIGHT) - 1) if gap is not None else 0
                code_left = min(code_left, line.x)
                builder.add(line, _code_text(line, code_left), "\n" * (blank + 1))
            continue

        if builder.kind == "table" and line.x >= TABLE_CELL_MIN_X:
            builder.add(line, text, "\n")
            continue
        if line.bold and line.size == 12.0 and TABLE_CELL_MIN_X <= line.x <= TABLE_HEADER_MAX_X:
            builder.open("table")
            builder.add(line, text, "\n")
            continue

        starts_item = bool(_LIST_START.match(text))
        if starts_item:
            builder.open("list_item")
            builder.add(line, text, " ")
            continue
        if builder.kind in {"paragraph", "list_item"} and previous is not None:
            wrapped = gap is not None and 0 < gap <= PARAGRAPH_GAP_FACTOR * max(line.size, previous.size)
            carried = (
                not same_page
                and not clean(previous.text).endswith(_TERMINAL)
                and text[:1].islower()
                and not previous.bold
            )
            if wrapped or carried:
                builder.add(line, text, " ")
                continue
        builder.open("paragraph")
        builder.add(line, text, " ")
    builder.close()
    full_text = builder.text()

    page_spans = []
    for number in range(1, len(pages) + 1):
        if number in builder.page_first:
            page_spans.append(PageSpan(number, builder.page_first[number], builder.page_last[number]))
        else:
            edge = page_spans[-1].end if page_spans else 0
            page_spans.append(PageSpan(number, edge, edge))

    sections: list[Section] = []
    starts = sorted(set(section_starts), key=lambda item: item[0])
    if not starts or starts[0][0] > 0:
        starts.insert(0, (0, (title,)))
    for position, (start, path) in enumerate(starts):
        end = starts[position + 1][0] if position + 1 < len(starts) else len(full_text)
        end_trimmed = len(full_text[:end].rstrip("\n")) if end > start else end
        if end_trimmed > start:
            sections.append(Section(path=path, start=start, end=end_trimmed))

    kinds = {kind: sum(1 for block in builder.blocks if block.kind == kind) for kind in BLOCK_KINDS}
    stats = {
        "pages": len(pages),
        "pages_with_text": sum(1 for span in page_spans if span.end > span.start),
        "toc_pages_dropped": len(skipped),
        "margin_lines_dropped": dropped_margin,
        "lines": len(kept),
        "chars": len(full_text),
        "outline_entries": len(outline),
        "outline_entries_unplaced": unplaced,
        "headings_matching_title": sum(1 for heading in headings.values() if heading.matched),
        "headings": len(headings),
        "sections": len(sections),
        "blocks": len(builder.blocks),
        **{f"blocks_{kind}": count for kind, count in kinds.items()},
    }
    return ParsedDocument(
        id=doc_id, title=title, text=full_text, pages=page_spans, blocks=builder.blocks, sections=sections, stats=stats
    )


def _run(kept: list[Line], start: int, belongs: Any) -> list[Line]:
    """The lines from `start` on that satisfy `belongs`, on the same page, stopping at the first that does not."""
    run = []
    for line in kept[start:]:
        if line.page != kept[start].page or not belongs(line):
            break
        run.append(line)
    return run


# --- files and cache -----------------------------------------------------------------


@dataclass(frozen=True)
class CorpusDocument:
    id: str
    title: str
    file_name: str
    sha256: str
    pages: int
    downloaded: str


def corpus_documents(settings: Settings) -> list[CorpusDocument]:
    raw = json.loads((settings.manifests_dir / "corpus.json").read_text(encoding="utf-8"))
    return [
        CorpusDocument(
            id=str(entry["id"]),
            title=str(entry["title"]),
            file_name=str(entry["name"]),
            sha256=str(entry["sha256"]),
            pages=int(entry["pages"]),
            downloaded=str(entry["downloaded"]),
        )
        for entry in raw["files"]
    ]


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def parse_pdf(doc_id: str, title: str, pdf_path: Path) -> ParsedDocument:
    return build_document(doc_id, title, extract_lines(pdf_path), read_outline(pdf_path))


def _to_json(document: ParsedDocument) -> dict[str, Any]:
    return {
        "id": document.id,
        "title": document.title,
        "text": document.text,
        "pages": [[p.number, p.start, p.end] for p in document.pages],
        "blocks": [[b.kind, b.start, b.end] for b in document.blocks],
        "sections": [[list(s.path), s.start, s.end] for s in document.sections],
        "stats": document.stats,
    }


def _from_json(raw: dict[str, Any]) -> ParsedDocument:
    return ParsedDocument(
        id=raw["id"],
        title=raw["title"],
        text=raw["text"],
        pages=[PageSpan(*item) for item in raw["pages"]],
        blocks=[Block(*item) for item in raw["blocks"]],
        sections=[Section(tuple(item[0]), item[1], item[2]) for item in raw["sections"]],
        stats=raw["stats"],
    )


def load_document(settings: Settings, document: CorpusDocument, sha256: str | None = None) -> ParsedDocument:
    """Parse one corpus PDF, or read the cached result for exactly this file and parser version."""
    pdf_path = settings.corpus_dir / document.file_name
    if not pdf_path.exists():
        raise FileNotFoundError(f"{pdf_path} is missing. Run `make corpus` first.")
    digest = sha256 or file_sha256(pdf_path)
    cache = settings.run_dir / "parsed" / f"{document.id}-{digest[:16]}-v{PARSER_VERSION}.json"
    if cache.exists():
        return _from_json(json.loads(cache.read_text(encoding="utf-8")))
    parsed = parse_pdf(document.id, document.title, pdf_path)
    cache.parent.mkdir(parents=True, exist_ok=True)
    cache.write_text(json.dumps(_to_json(parsed), ensure_ascii=False), encoding="utf-8")
    return parsed


def load_corpus(settings: Settings) -> dict[str, ParsedDocument]:
    return {document.id: load_document(settings, document) for document in corpus_documents(settings)}


def main() -> None:
    settings = load_settings()
    as_json = "--json" in sys.argv[1:]
    report = {}
    for document in corpus_documents(settings):
        parsed = load_document(settings, document)
        report[document.id] = parsed.stats
        if not as_json:
            stats = parsed.stats
            print(
                f"{document.id}: {stats['pages']:,} pages ({stats['toc_pages_dropped']} table-of-contents pages "
                f"dropped), {stats['chars']:,} characters, {stats['sections']:,} sections, "
                f"{stats['blocks']:,} blocks ({stats['blocks_code']:,} code, {stats['blocks_table']:,} table); "
                f"{stats['headings_matching_title']:,} of {stats['headings']:,} outline entries landed on a line "
                "that starts with their title"
            )
    if as_json:
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
