"""Two chunking strategies over the same parsed text.

page_window  The common baseline. For each page, windows of 180 words that overlap by
             40 words. A window never crosses a page. It knows nothing about sections.

section      Follows the outline. A chunk never crosses a section boundary. Inside a
             section, whole blocks (paragraphs, list items, code blocks, tables) are
             packed up to a target number of tokens. A code block or table stays in one
             chunk unless it alone is larger than the hard cap, in which case it is
             split between lines. A heading or a one-line label is never left at the
             end of a chunk. Each chunk carries its section path as a header, and the
             header is embedded and indexed in front of the body.

In both strategies `body == text[char_start:char_end]`, so a chunk maps back to a
character span and, through the page offsets, to pages.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Callable
from dataclasses import dataclass

from ragbench.parse import Block, ParsedDocument, section_label

PAGE_WINDOW = "page_window"
SECTION = "section"

WINDOW_WORDS = 180
OVERLAP_WORDS = 40

# Default target. The value used by `make ingest` is the one in config/retrieval.json,
# chosen on the dev split by `make tune`.
SECTION_TARGET_TOKENS = 384
# A block larger than this is split. The encoders' batch size (supervisor.py) is set above it.
MAX_CHUNK_TOKENS = 1024

_WORD = re.compile(r"\S+")
_SENTENCE_END = re.compile(r"(?<=[.!?])\s+")
KEEP_WITH_NEXT = {"heading", "label"}
SPLIT_BY_LINE = {"code", "table"}

CountTokens = Callable[[str], int]


@dataclass(frozen=True)
class Chunk:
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

    @property
    def embedded_text(self) -> str:
        return f"{self.header}\n{self.body}" if self.header else self.body

    @property
    def content_hash(self) -> str:
        key = f"{self.char_start}:{self.char_end}\n{self.header}\n{self.body}"
        return hashlib.sha256(key.encode("utf-8")).hexdigest()


def _make(document: ParsedDocument, strategy: str, ordinal: int, start: int, end: int, path: str, header: str) -> Chunk:
    page_start, page_end = document.page_range(start, end)
    return Chunk(
        document_id=document.id,
        strategy=strategy,
        ordinal=ordinal,
        section_path=path,
        page_start=page_start,
        page_end=page_end,
        char_start=start,
        char_end=end,
        header=header,
        body=document.text[start:end],
    )


def page_window_chunks(
    document: ParsedDocument, window: int = WINDOW_WORDS, overlap: int = OVERLAP_WORDS, strategy: str = PAGE_WINDOW
) -> list[Chunk]:
    if not 0 <= overlap < window:
        raise ValueError("overlap must be smaller than the window")
    step = window - overlap
    chunks: list[Chunk] = []
    for page in document.pages:
        words = [
            (m.start() + page.start, m.end() + page.start) for m in _WORD.finditer(document.text[page.start : page.end])
        ]
        first = 0
        while first < len(words):
            last = min(first + window, len(words))
            chunks.append(_make(document, strategy, len(chunks), words[first][0], words[last - 1][1], "", ""))
            if last == len(words):
                break
            first += step
    return chunks


@dataclass(frozen=True)
class _Unit:
    start: int
    end: int
    tokens: int
    kind: str
    whole: bool  # False for a piece of a block that had to be split


def _pieces(text: str, offset: int, pattern: re.Pattern[str]) -> list[tuple[int, int]]:
    """Spans of `text` between matches of `pattern` (the separators belong to no piece)."""
    spans = []
    position = 0
    for match in pattern.finditer(text):
        if match.start() > position:
            spans.append((offset + position, offset + match.start()))
        position = match.end()
    if position < len(text):
        spans.append((offset + position, offset + len(text)))
    return spans


_NEWLINES = re.compile(r"\n+")
_SPACE = re.compile(r"\s+")


def _split_block(text: str, block: Block, count: CountTokens, limit: int) -> list[_Unit]:
    """Split a block that is over the cap: by lines for code and tables, by sentences otherwise.

    A piece that is still over the cap (one very long line) is split between words.
    Neighbouring pieces are then merged back up to the cap, so a split block becomes as
    few units as possible.
    """
    body = text[block.start : block.end]
    pattern = _NEWLINES if block.kind in SPLIT_BY_LINE else _SENTENCE_END
    small: list[tuple[int, int, int]] = []
    for start, end in _pieces(body, block.start, pattern):
        tokens = count(text[start:end])
        if tokens <= limit:
            small.append((start, end, tokens))
            continue
        words = _pieces(text[start:end], start, _SPACE)
        run_start = words[0][0]
        run_end = words[0][1]
        for word_start, word_end in words[1:]:
            if count(text[run_start:word_end]) > limit:
                small.append((run_start, run_end, count(text[run_start:run_end])))
                run_start = word_start
            run_end = word_end
        small.append((run_start, run_end, count(text[run_start:run_end])))
    merged: list[_Unit] = []
    current: tuple[int, int, int] | None = None
    for start, end, tokens in small:
        if current is not None and current[2] + tokens <= limit:
            current = (current[0], end, current[2] + tokens)
        else:
            if current is not None:
                merged.append(_Unit(current[0], current[1], current[2], block.kind, whole=False))
            current = (start, end, tokens)
    if current is not None:
        merged.append(_Unit(current[0], current[1], current[2], block.kind, whole=False))
    return merged


def section_chunks(
    document: ParsedDocument,
    count: CountTokens,
    target_tokens: int = SECTION_TARGET_TOKENS,
    max_tokens: int = MAX_CHUNK_TOKENS,
    strategy: str = SECTION,
) -> list[Chunk]:
    if target_tokens > max_tokens:
        raise ValueError("the target cannot be above the hard cap")
    chunks: list[Chunk] = []
    block_index = 0
    blocks = document.blocks
    for section in document.sections:
        while block_index < len(blocks) and blocks[block_index].end <= section.start:
            block_index += 1
        units: list[_Unit] = []
        scan = block_index
        while scan < len(blocks) and blocks[scan].start < section.end:
            block = blocks[scan]
            tokens = count(document.text[block.start : block.end])
            if tokens <= max_tokens:
                units.append(_Unit(block.start, block.end, tokens, block.kind, whole=True))
            else:
                units.extend(_split_block(document.text, block, count, max_tokens))
            scan += 1
        block_index = scan
        if all(unit.kind == "heading" for unit in units):
            continue  # a heading with nothing under it: its title is already in its children's paths
        label = section_label(section.path)
        for group in _pack(units, target_tokens, max_tokens):
            chunks.append(_make(document, strategy, len(chunks), group[0].start, group[-1].end, label, label))
    return chunks


def _pack(units: list[_Unit], target: int, limit: int) -> list[list[_Unit]]:
    """Greedy packing of a section's units into groups of about `target` tokens."""
    groups: list[list[_Unit]] = []
    current: list[_Unit] = []
    size = 0
    for unit in units:
        has_content = any(item.kind not in KEEP_WITH_NEXT for item in current)
        if current and has_content and size + unit.tokens > target:
            carried: list[_Unit] = []
            while current and current[-1].kind in KEEP_WITH_NEXT:
                carried.insert(0, current.pop())
            groups.append(current)
            current = carried
            size = sum(item.tokens for item in current)
        current.append(unit)
        size += unit.tokens
    if current:
        tail = sum(item.tokens for item in current)
        previous = sum(item.tokens for item in groups[-1]) if groups else 0
        if groups and tail < target // 4 and previous + tail <= limit:
            groups[-1].extend(current)  # do not leave a sliver at the end of a section
        else:
            groups.append(current)
    return groups
