"""Fixtures shared by the unit tests: a hand-built document and a small PDF made with fpdf2."""

from __future__ import annotations

from pathlib import Path

import pytest
from fpdf import FPDF

from ragbench.parse import Line, OutlineEntry, ParsedDocument, build_document

PAGE_HEIGHT = 792.0
BODY_X = 36.0
TABLE_X = 43.8
CODE_X = 44.0


def line(
    page: int, y: float, text: str, *, x: float = BODY_X, size: float = 12.0, bold: bool = False, mono: bool = False
) -> Line:
    return Line(page=page, x=x, y=y, y_end=y, size=size, mono=mono, bold=bold, text=text)


def header(page: int) -> Line:
    return line(page, 757.1, "Example Guide", size=8.0)


def footer(page: int, label: str) -> Line:
    return line(page, 52.5, f"{label} {page}", size=8.0)


def sample_lines() -> tuple[list[list[Line]], list[OutlineEntry]]:
    """Four pages: a cover, a table of contents, and two pages of content with every block kind."""
    cover = [line(1, 400.0, "Example Guide", size=24.0, bold=True)]
    contents = [
        header(2),
        line(2, 726.8, "Table of Contents", size=18.0, bold=True),
        line(2, 696.6, "Alpha ........ 1", bold=True),
        line(2, 678.6, "Alpha details ........ 1", x=52.0),
        line(2, 660.6, "Beta ........ 2", bold=True),
        footer(2, "iii"),
    ]
    page3 = [
        header(3),
        line(3, 715.0, "Alpha", size=20.0, bold=True),
        line(3, 681.0, "Alpha is the first chapter. It introduces"),
        line(3, 663.0, "the widgets and how they are counted."),
        line(3, 633.0, "A second paragraph about alpha follows here."),
        line(3, 600.0, "Alpha details", size=16.0, bold=True),
        line(3, 570.0, "• First item of the list, which is long enough"),
        line(3, 552.0, "to wrap onto a second line.", x=48.0),
        line(3, 530.0, "• Second item."),
        line(3, 500.0, "Run this command:"),
        line(3, 470.0, "widget create \\", x=CODE_X, size=10.0, mono=True),
        line(3, 455.0, "--name demo", x=56.0, size=10.0, mono=True),
        line(3, 425.0, "widget list", x=CODE_X, size=10.0, mono=True),
        line(3, 390.0, "Limits", bold=True),
        line(3, 350.0, "Quota Value", x=TABLE_X, bold=True),
        line(3, 320.0, "Widgets per account 100", x=TABLE_X),
        line(3, 290.0, "Widget name length 64", x=TABLE_X),
        line(3, 250.0, "The table above lists the default quotas and this sentence does not end"),
        footer(3, "Alpha details"),
    ]
    page4 = [
        header(4),
        line(4, 730.0, "on the page where it started."),
        line(4, 690.0, "Beta", size=20.0, bold=True),
        line(4, 660.0, "Beta is the second chapter."),
        line(4, 620.0, "Beta empty heading", size=16.0, bold=True),
        line(4, 580.0, "Beta notes", size=16.0, bold=True),
        line(4, 550.0, "Notes about beta mention the InvokeWidget operation."),
        footer(4, "Beta"),
    ]
    outline = [
        OutlineEntry(level=0, title="Example Guide", page=1, top=543.0),
        OutlineEntry(level=0, title="Table of Contents", page=2, top=744.9),
        OutlineEntry(level=0, title="Alpha", page=3, top=744.9),
        OutlineEntry(level=1, title="Alpha details", page=3, top=625.0),
        OutlineEntry(level=0, title="Beta", page=4, top=715.0),
        OutlineEntry(level=1, title="Beta empty heading", page=4, top=645.0),
        OutlineEntry(level=1, title="Beta notes", page=4, top=605.0),
    ]
    return [cover, contents, page3, page4], outline


@pytest.fixture
def sample_document() -> ParsedDocument:
    pages, outline = sample_lines()
    return build_document("example", "Example Guide", pages, outline)


def write_sample_pdf(path: Path) -> None:
    """A three-page PDF with an outline, a running header and footer, code and a table.

    Positions follow the layout the parser expects: body text at x=36 in 12 pt with 18 pt
    between wrapped lines, code in 10 pt Courier at x=44, table cells at x=43.8.
    """
    pdf = FPDF(unit="pt", format="letter")
    pdf.set_auto_page_break(False)

    def put(
        y: float, text: str, *, x: float = BODY_X, size: float = 12.0, style: str = "", family: str = "helvetica"
    ) -> None:
        pdf.set_font(family, style=style, size=size)
        pdf.text(x, PAGE_HEIGHT - y, text)

    def margins(label: str) -> None:
        put(757.1, "Example Guide", size=8.0)
        put(52.5, label, size=8.0)

    def heading(y: float, text: str, level: int, size: float) -> None:
        pdf.set_y(PAGE_HEIGHT - y - size - 6.0)  # the outline target sits above the heading line
        pdf.start_section(text, level=level)
        put(y, text, size=size, style="B")

    pdf.add_page()
    put(400.0, "Example Guide", size=24.0, style="B")

    pdf.add_page()
    margins("Alpha 1")
    heading(715.0, "Alpha", 0, 20.0)
    put(681.0, "Alpha is the first chapter. It introduces")
    put(663.0, "the widgets and how they are counted.")
    put(633.0, "A second paragraph about alpha follows here.")
    heading(600.0, "Alpha details", 1, 16.0)
    put(570.0, "Run this command:")
    put(540.0, "widget create \\", x=CODE_X, size=10.0, family="courier")
    put(525.0, "--name demo", x=56.0, size=10.0, family="courier")
    put(480.0, "Quota Value", x=TABLE_X, style="B")
    put(450.0, "Widgets per account 100", x=TABLE_X)
    put(420.0, "Widget name length 64", x=TABLE_X)
    put(380.0, "The table above lists the default quotas.")

    pdf.add_page()
    margins("Beta 2")
    heading(715.0, "Beta", 0, 20.0)
    put(681.0, "Beta is the second chapter.")
    heading(640.0, "Beta notes", 1, 16.0)
    put(610.0, "Notes about beta mention the InvokeWidget operation.")
    pdf.output(str(path))
