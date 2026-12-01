"""The practice set: questions the teacher writes from the corpus, checked by code.

    python -m ragbench.teach.practice            # write teach/practice.yaml (calls the teacher)
    python -m ragbench.teach.practice --append   # a second pass: more items from passages not used yet
    python -m ragbench.teach.practice --stats    # print what the file holds

Teaching never touches the base evaluation's test questions. The teacher is given sampled
passages (section chunks) and writes, for each, a question of a requested kind with the
verbatim evidence quote, the `must_include` patterns and a model answer. Code keeps an
item only when all of this holds:

- every evidence quote is found word for word in its passage and exactly once in the
  parsed text of its document, so it is retrieval gold in the same way as the quotes of
  the base evaluation;
- `must_include` patterns are regular expressions, the model answer satisfies them, and
  the question does not already contain them;
- the model answer cites its passage;
- the question is not a near-copy of the passage (no run of six words in common), and a
  paraphrase question shares at most 25% of its content words with the evidence, the
  rule of the base set;
- an exact-term question names an identifier that is in the passage; a cross-lingual
  question is in Spanish;
- for an unanswerable item the teacher also returns search patterns, and none of them
  matches anywhere in the parsed text of the two guides.

Two exclusions keep the test split out of the teaching:

- a passage is never sampled when its character span overlaps an evidence quote of any
  question of the base evaluation (test or dev);
- a practice question is dropped when the cosine similarity of its embedding to any base
  evaluation question is above 0.80. Among the base questions themselves the nearest
  other question is at 0.63 in the median and at 0.83 at the 90th percentile.

The split into `teach` and `validation` comes from a hash of the item id alone.
"""

from __future__ import annotations

import argparse
import hashlib
import random
import re
from collections import Counter
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ragbench.answer import cited_numbers, is_refusal
from ragbench.config import ROOT
from ragbench.evalset import PARAPHRASE_MAX_OVERLAP, Question, contains_expected_fact, content_overlap
from ragbench.scoring import Span
from ragbench.teach.schemas import PracticeBatch, PracticeDraft
from ragbench.teach.teacher import TeacherClient, TeacherError, TeacherRequest

PRACTICE_PATH = ROOT / "teach" / "practice.yaml"
SIMILARITY_CUTOFF = 0.80
DUPLICATE_CUTOFF = 0.92
VALIDATION_SHARE = 0.5
MIN_QUOTE_CHARS = 40
MAX_QUOTE_CHARS = 600
COPY_RUN_WORDS = 6
SLOTS_PER_CALL = 8
SEED = 20261201

# Requested slots per kind, in roughly the proportions of the base set (26% exact term, 32%
# paraphrase, 10% multi-section, 13% cross-lingual, 18% unanswerable), with more paraphrase
# slots because the 25% word rule drops more of them.
DEFAULT_SLOTS = {
    "exact_term": 92,
    "paraphrase": 128,
    "multi_section": 40,
    "cross_lingual": 48,
    "near_miss": 34,
    "outside": 34,
}
# A second pass asks for what the first pass kept too few of. Exact-term items are dropped most often,
# because the guides repeat many sentences and a quote that occurs twice cannot be gold.
APPEND_SLOTS = {
    "exact_term": 70,
    "paraphrase": 40,
    "multi_section": 30,
    "cross_lingual": 10,
    "near_miss": 14,
    "outside": 14,
}
PREFIX = {"exact_term": "et", "paraphrase": "pp", "multi_section": "ms", "cross_lingual": "xl", "unanswerable": "un"}


@dataclass(frozen=True)
class Passage:
    chunk_id: int
    document: str
    section_path: str
    char_start: int
    char_end: int
    text: str

    @property
    def span(self) -> Span:
        return Span(self.document, self.char_start, self.char_end)


@dataclass(frozen=True)
class Slot:
    number: int
    kind: str  # one of DEFAULT_SLOTS
    passages: tuple[Passage, ...]  # none for "outside", two for "multi_section"


@dataclass(frozen=True)
class PracticeItem:
    id: str
    kind: str
    subkind: str | None
    document: str | None
    split: str  # "teach" or "validation"
    question: str
    evidence: tuple[str, ...]
    must_include: tuple[str, ...]
    model_answer: str
    source_chunks: tuple[int, ...]
    note: str | None = None

    def as_question(self) -> Question:
        return Question(
            id=self.id,
            kind=self.kind,
            subkind=self.subkind,
            document=self.document,
            split=self.split,
            question=self.question,
            evidence=self.evidence,
            must_include=self.must_include,
            note=self.note,
        )


# --- the two exclusions ----------------------------------------------------------------------


def overlaps(a: Span, b: Span) -> bool:
    return a.document == b.document and a.start < b.end and b.start < a.end


def excluded(passage: Span, evidence: Sequence[Span]) -> bool:
    """True when the passage shares even one character with an evidence quote of the base evaluation."""
    return any(overlaps(passage, quote) for quote in evidence)


def cosine(a: Sequence[float], b: Sequence[float]) -> float:
    """Cosine of two unit vectors (the embedding server returns them normalised)."""
    return sum(x * y for x, y in zip(a, b, strict=True))


def nearest(vector: Sequence[float], others: Sequence[Sequence[float]]) -> float:
    return max((cosine(vector, other) for other in others), default=-1.0)


def too_similar(
    vector: Sequence[float], evaluation: Sequence[Sequence[float]], cutoff: float = SIMILARITY_CUTOFF
) -> bool:
    return nearest(vector, evaluation) > cutoff


def assign_split(item_id: str, validation_share: float = VALIDATION_SHARE) -> str:
    bucket = int(hashlib.sha256(item_id.encode()).hexdigest()[:8], 16) / 0xFFFFFFFF
    return "validation" if bucket < validation_share else "teach"


# --- sampling passages -------------------------------------------------------------------------

_WORDS = re.compile(r"[A-Za-z]{3,}")


def readable(text: str) -> bool:
    """Prose enough to ask a question about: sentences, and not mostly code, JSON or a table of ids."""
    words = _WORDS.findall(text)
    if len(words) < 60 or text.count(". ") < 2:
        return False
    symbols = sum(text.count(ch) for ch in '{}[]<>="|\\')
    return symbols / max(len(text), 1) < 0.03


def sample_passages(pool: Sequence[Passage], evidence: Sequence[Span], count: int, seed: int = SEED) -> list[Passage]:
    """`count` passages in a seeded random order, never one that overlaps an evaluation evidence quote,
    and at most one per section, so the practice set is spread over the guides."""
    allowed = [p for p in pool if readable(p.text) and not excluded(p.span, evidence)]
    rng = random.Random(seed)
    rng.shuffle(allowed)
    chosen: list[Passage] = []
    sections: set[tuple[str, str]] = set()
    for passage in allowed:
        key = (passage.document, passage.section_path)
        if key in sections:
            continue
        sections.add(key)
        chosen.append(passage)
        if len(chosen) == count:
            break
    return chosen


def partner_for(passage: Passage, pool: Sequence[Passage], evidence: Sequence[Span], used: set[int]) -> Passage | None:
    """A second passage for a multi-section slot: same chapter, another section, the nearest one in the document."""
    chapter = " > ".join(passage.section_path.split(" > ")[:3])
    candidates = [
        other
        for other in pool
        if other.document == passage.document
        and other.chunk_id not in used
        and other.section_path != passage.section_path
        and other.section_path.startswith(chapter)
        and readable(other.text)
        and not excluded(other.span, evidence)
    ]
    if not candidates:
        return None
    return min(candidates, key=lambda other: (abs(other.char_start - passage.char_start), other.chunk_id))


def plan_slots(
    pool: Sequence[Passage],
    evidence: Sequence[Span],
    wanted: dict[str, int],
    seed: int = SEED,
    first_number: int = 1,
    taken: frozenset[int] = frozenset(),
) -> list[Slot]:
    """Slots numbered from `first_number`, from passages whose chunk ids are not in `taken`."""
    pool = [passage for passage in pool if passage.chunk_id not in taken]
    with_passage = sum(count for kind, count in wanted.items() if kind != "outside")
    passages = sample_passages(pool, evidence, with_passage, seed)
    kinds = [kind for kind, count in wanted.items() for _ in range(count)]
    random.Random(seed + 1).shuffle(kinds)
    used = {passage.chunk_id for passage in passages}
    supply = iter(passages)
    slots: list[Slot] = []
    for kind in kinds:
        number = first_number + len(slots)
        if kind == "outside":
            slots.append(Slot(number, kind, ()))
            continue
        first = next(supply, None)
        if first is None:
            break
        if kind == "multi_section":
            second = partner_for(first, pool, evidence, used)
            if second is None:
                slots.append(Slot(number, "paraphrase", (first,)))
                continue
            used.add(second.chunk_id)
            slots.append(Slot(number, kind, (first, second)))
        else:
            slots.append(Slot(number, kind, (first,)))
    return slots


# --- what the teacher is asked -------------------------------------------------------------------

SYSTEM = """You write practice questions for a small question-answering system over two AWS guides: the Amazon \
Bedrock User Guide and the Amazon Bedrock AgentCore Developer Guide. The system retrieves passages from the guides \
and a small local model answers from them with citations. Your questions are used to coach that model, so each one \
must have a single checkable answer that is stated in the passage you are given.

You receive numbered slots. Each slot names a kind and gives the passage (or passages) to write from. Return one \
item per slot, with the slot's number. Code checks every item and drops the ones that break a rule, so follow the \
rules exactly.

Fields of an item:
- usable: false when the passage cannot support a good question of the requested kind (it is boilerplate, a list of \
identifiers with nothing to ask, or lacks what the kind needs). Then leave the other fields empty.
- question: one question a user of these services might really ask. It must be answerable from the passage alone and \
must not be a near-copy of a sentence of the passage (never reuse six consecutive words).
- evidence: the sentence or two of the passage that contain the answer, copied character for character (same \
punctuation, same dashes and quotation marks), 40 to 600 characters, from within one paragraph. One quote per \
passage: one for most kinds, two for multi_section (first from passage A, then from passage B). The guides repeat \
boilerplate sentences in many places and a quote that occurs twice in a guide is dropped, so quote a sentence that \
is specific to this passage.
- must_include: one to three short strings or regular expressions (matched case-insensitively) that every correct \
answer has to contain: the number, the identifier, the key term, or yes/no. Keep each one minimal and tolerant, for \
example "24" or "IAM" or "subscri". They must not all appear in the question, and your model answer must match them.
- model_answer: the ideal answer in one or two sentences, in the language of the question, ending each sentence \
with the citation [1] (for multi_section, [1] for a fact from passage A and [2] for a fact from passage B).
- absent_patterns: only for unanswerable kinds, otherwise empty.

Kinds:
- exact_term: the question names a specific identifier that appears in the passage (an API operation, a parameter, \
a quota name, an error code, an IAM action, a field or metric name) and asks something the passage says about it. \
Write the identifier in the question exactly as the passage writes it (camelCase, snake_case, dotted, hyphenated or \
upper case). A passage without such an identifier is not usable for this kind.
- paraphrase: the question describes the situation in a user's own words and uses none of the passage's distinctive \
words. At most a quarter of the question's content words may also occur in your evidence quote, so replace feature \
names and technical terms with plain descriptions of what they do. Example: for a passage saying "Each job has a \
timeout, 24 hours by default", ask "How long may bulk processing run before the service stops it if I change \
nothing?"
- multi_section: two passages are given. The question needs one fact from each of them. If the two passages have no \
natural joint question, set usable to false.
- cross_lingual: the question and the model answer are in Spanish; the passage and the evidence stay in English. \
Choose must_include strings that a Spanish answer still contains: numbers, identifiers, product terms.
- near_miss (unanswerable): a question on the passage's topic that sounds as if these guides would answer it, but \
that neither the passage nor, to your knowledge, the guides answer: a specific limit, default, date, price or \
internal detail that the documentation does not state. evidence and must_include stay empty, model_answer is \
exactly "Not in the documents." Give one to three absent_patterns: regular expressions for the wording the guides \
would have to contain if they did answer it (for example a term the question introduces). Code confirms that none \
of them matches anywhere in the guides and drops the item otherwise.
- outside (unanswerable): no passage is given. Ask about another AWS service or general knowledge that these two \
guides clearly do not cover (for example Amazon S3 storage classes, Amazon EC2 instance types, a history date). \
Same fields as near_miss; the absent_patterns are specific terms of the answer or the topic.

Spread the questions over different question forms (what, how many, which, can I, what happens when). Do not write \
trick questions."""

KIND_LABEL = {
    "exact_term": "exact_term",
    "paraphrase": "paraphrase",
    "multi_section": "multi_section",
    "cross_lingual": "cross_lingual",
    "near_miss": "near_miss (unanswerable)",
    "outside": "outside (unanswerable)",
}


def slot_prompt(slots: Sequence[Slot], titles: dict[str, str]) -> str:
    parts = [f"Write one item for each of these {len(slots)} slots."]
    for slot in slots:
        lines = [f"=== SLOT {slot.number} | kind: {KIND_LABEL[slot.kind]} ==="]
        if not slot.passages:
            lines.append("(no passage)")
        for letter, passage in zip("AB", slot.passages, strict=False):
            name = f"PASSAGE {letter}" if len(slot.passages) > 1 else "PASSAGE"
            title = titles.get(passage.document, passage.document)
            lines.append(f"{name} from {title}, section: {passage.section_path}")
            lines.append(passage.text.strip())
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


# --- checking what the teacher wrote ---------------------------------------------------------------

_SPANISH = re.compile(
    r"[¿¡ñáéíóú]|\b(?:qué|cómo|cuál|cuánt\w+|puedo|para|una?|el|la|los|las|del|es|por|con)\b", re.IGNORECASE
)
_IDENTIFIER = re.compile(
    r"[A-Za-z][A-Za-z0-9]*(?:[_:.\-/][A-Za-z0-9]+)+|[a-z]+[A-Z][A-Za-z0-9]*|[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*|[A-Z]{3,}"
)
_TOKEN = re.compile(r"\w+", flags=re.UNICODE)


def find_quote(quote: str, passage: str) -> str | None:
    """The passage's own text for this quote: found as written, or with only its white space differing."""
    quote = quote.strip()
    if not quote:
        return None
    if quote in passage:
        return quote
    pieces = [re.escape(piece) for piece in quote.split()]
    match = re.search(r"\s+".join(pieces), passage)
    return match.group(0) if match else None


def shares_run(question: str, passage: str, words: int = COPY_RUN_WORDS) -> bool:
    """Does the question reuse `words` consecutive words of the passage?"""
    asked = [token.lower() for token in _TOKEN.findall(question)]
    source = " " + " ".join(token.lower() for token in _TOKEN.findall(passage)) + " "
    return any(" " + " ".join(asked[i : i + words]) + " " in source for i in range(len(asked) - words + 1))


def names_identifier(question: str, passage: str) -> bool:
    return any(match.group(0) in passage for match in _IDENTIFIER.finditer(question))


def check_draft(slot: Slot, draft: PracticeDraft, texts: dict[str, str]) -> tuple[PracticeItem | None, str | None]:
    """(item, None) when the draft holds, (None, reason) when it is dropped. The id and split are set later."""
    if not draft.usable:
        return None, "the teacher marked the passage as not usable"
    question = " ".join(draft.question.split())
    if len(question) < 15 or not question.endswith("?"):
        return None, "not a question"
    unanswerable = slot.kind in ("near_miss", "outside")
    if unanswerable:
        patterns = [p for p in draft.absent_patterns if p.strip()]
        if not patterns:
            return None, "an unanswerable item needs search patterns"
        for pattern in patterns:
            try:
                compiled = re.compile(pattern, flags=re.IGNORECASE)
            except re.error:
                return None, "a search pattern is not a regular expression"
            if len(pattern) < 4:
                return None, "a search pattern is too short to mean anything"
            for document, text in texts.items():
                if compiled.search(text):
                    return None, f"a search pattern matches in {document}, so the guides may answer the question"
        note = "teacher's search patterns, none found in the parsed text of either guide: " + "; ".join(patterns)
        return (
            PracticeItem(
                id="",
                kind="unanswerable",
                subkind=slot.kind,
                document=slot.passages[0].document if slot.passages else None,
                split="",
                question=question,
                evidence=(),
                must_include=(),
                model_answer="Not in the documents.",
                source_chunks=tuple(p.chunk_id for p in slot.passages),
                note=note,
            ),
            None,
        )

    if len(draft.evidence) != len(slot.passages):
        return None, "wrong number of evidence quotes"
    evidence: list[str] = []
    for quote, passage in zip(draft.evidence, slot.passages, strict=True):
        found = find_quote(quote, passage.text)
        if found is None:
            return None, "an evidence quote is not word for word in its passage"
        if not MIN_QUOTE_CHARS <= len(found) <= MAX_QUOTE_CHARS:
            return None, "an evidence quote is too short or too long"
        document_text = texts[passage.document]
        first = document_text.find(found)
        if first == -1 or document_text.find(found, first + 1) != -1:
            return None, "an evidence quote is not found exactly once in the parsed text"
        evidence.append(found)
    must_include = [pattern.strip() for pattern in draft.must_include if pattern.strip()]
    if not 1 <= len(must_include) <= 3:
        return None, "must_include needs one to three patterns"
    for pattern in must_include:
        try:
            re.compile(pattern)
        except re.error:
            return None, "a must_include pattern is not a regular expression"
    answer = draft.model_answer.strip()
    if is_refusal(answer) or not contains_expected_fact(answer, tuple(must_include)):
        return None, "the model answer does not satisfy must_include"
    if contains_expected_fact(question, tuple(must_include)):
        return None, "the question already contains the expected fact"
    cited = cited_numbers(answer)
    if not cited or any(n < 1 or n > len(slot.passages) for n in cited):
        return None, "the model answer does not cite its passage"
    if slot.kind == "multi_section" and set(cited) != {1, 2}:
        return None, "a multi-section model answer must cite both passages"
    if any(shares_run(question, passage.text) for passage in slot.passages):
        return None, "the question is a near-copy of the passage"
    if slot.kind == "paraphrase" and content_overlap(question, tuple(evidence)) > PARAPHRASE_MAX_OVERLAP:
        return None, "a paraphrase question shares more than 25% of its content words with the evidence"
    if slot.kind == "exact_term" and not any(names_identifier(question, passage.text) for passage in slot.passages):
        return None, "an exact-term question names no identifier of the passage"
    if slot.kind == "cross_lingual" and len(_SPANISH.findall(question)) < 2:
        return None, "a cross-lingual question must be in Spanish"
    return (
        PracticeItem(
            id="",
            kind=slot.kind,
            subkind=None,
            document=slot.passages[0].document,
            split="",
            question=question,
            evidence=tuple(evidence),
            must_include=tuple(must_include),
            model_answer=answer,
            source_chunks=tuple(p.chunk_id for p in slot.passages),
        ),
        None,
    )


@dataclass
class BuildReport:
    requested: dict[str, int]
    drafted: int
    kept: list[PracticeItem]
    dropped: dict[str, int]
    failed_calls: int


def finish(
    checked: Sequence[tuple[Slot, PracticeItem]],
    vectors: Sequence[Sequence[float]],
    evaluation_vectors: Sequence[Sequence[float]],
    dropped: Counter[str],
    existing_vectors: Sequence[Sequence[float]] = (),
) -> list[PracticeItem]:
    """Apply the similarity exclusions, then give every kept item its id and its split.

    `existing_vectors` are the questions an earlier pass kept; a new item must not duplicate them either.
    """
    kept: list[PracticeItem] = []
    kept_vectors: list[Sequence[float]] = list(existing_vectors)
    for (slot, item), vector in zip(checked, vectors, strict=True):
        if too_similar(vector, evaluation_vectors):
            dropped[f"more similar than {SIMILARITY_CUTOFF} to a question of the base evaluation"] += 1
            continue
        if nearest(vector, kept_vectors) > DUPLICATE_CUTOFF:
            dropped["a near-duplicate of another practice question"] += 1
            continue
        item_id = f"pr-{PREFIX[item.kind]}-{slot.number:04d}"
        kept.append(
            PracticeItem(
                id=item_id,
                kind=item.kind,
                subkind=item.subkind,
                document=item.document,
                split=assign_split(item_id),
                question=item.question,
                evidence=item.evidence,
                must_include=item.must_include,
                model_answer=item.model_answer,
                source_chunks=item.source_chunks,
                note=item.note,
            )
        )
        kept_vectors.append(vector)
    return kept


def draft_batches(
    teacher: TeacherClient, slots: Sequence[Slot], titles: dict[str, str], effort: str, max_tokens: int, workers: int
) -> tuple[list[tuple[Slot, PracticeDraft]], int]:
    """Ask the teacher for every slot, a few slots per call. Returns the drafts and how many calls failed."""
    from concurrent.futures import ThreadPoolExecutor

    from ragbench.teach.budget import BudgetExceededError

    batches = [list(slots[i : i + SLOTS_PER_CALL]) for i in range(0, len(slots), SLOTS_PER_CALL)]

    def one(batch: list[Slot]) -> list[tuple[Slot, PracticeDraft]] | None:
        request = TeacherRequest(
            purpose="practice",
            system=SYSTEM,
            user=slot_prompt(batch, titles),
            schema=PracticeBatch,
            max_tokens=max_tokens,
            effort=effort,
        )
        try:
            reply = teacher.ask(request, PracticeBatch)
        except BudgetExceededError as error:
            print(f"practice: stopped by the budget guard: {error}")
            return None
        except TeacherError as error:
            print(f"practice: a call failed and its slots are skipped: {error}")
            return None
        by_number = {slot.number: slot for slot in batch}
        return [(by_number[draft.slot], draft) for draft in reply.items if draft.slot in by_number]

    drafts: list[tuple[Slot, PracticeDraft]] = []
    failed = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        for position, result in enumerate(pool.map(one, batches), start=1):
            if result is None:
                failed += 1
            else:
                drafts.extend(result)
            print(f"practice: {position}/{len(batches)} calls, {len(drafts)} drafts, {teacher.guard.spent():.2f} USD")
    return drafts, failed


def save_items(items: Sequence[PracticeItem], path: Path = PRACTICE_PATH) -> None:
    header = (
        "# The practice set. Written by the teacher model (Claude Opus 5.5) from sampled passages of the snapshot in\n"
        "# manifests/corpus.json and checked by code (ragbench.teach.practice). Used only for coaching: the teach\n"
        "# split shows the teacher where the student fails, the validation split decides whether a change is kept.\n"
        "# No passage here overlaps an evidence quote of eval/questions.yaml.\n"
    )
    entries = []
    for item in items:
        entry: dict[str, Any] = {"id": item.id, "kind": item.kind}
        if item.subkind is not None:
            entry["subkind"] = item.subkind
        entry.update({"document": item.document, "split": item.split, "question": item.question})
        entry["evidence"] = list(item.evidence)
        entry["must_include"] = list(item.must_include)
        entry["model_answer"] = item.model_answer
        entry["source_chunks"] = list(item.source_chunks)
        if item.note is not None:
            entry["note"] = item.note
        entries.append(entry)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(header + yaml.safe_dump(entries, sort_keys=False, allow_unicode=True, width=120), encoding="utf-8")


def load_items(path: Path = PRACTICE_PATH) -> list[PracticeItem]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    return [
        PracticeItem(
            id=str(entry["id"]),
            kind=str(entry["kind"]),
            subkind=entry.get("subkind"),
            document=entry.get("document"),
            split=str(entry["split"]),
            question=str(entry["question"]),
            evidence=tuple(entry.get("evidence", [])),
            must_include=tuple(entry.get("must_include", [])),
            model_answer=str(entry["model_answer"]),
            source_chunks=tuple(int(n) for n in entry.get("source_chunks", [])),
            note=entry.get("note"),
        )
        for entry in raw
    ]


def locate_gold(items: Sequence[PracticeItem], texts: dict[str, str]) -> dict[str, list[Span]]:
    """Evidence quotes to character spans, as the base evaluation does for its own questions."""
    gold: dict[str, list[Span]] = {}
    for item in items:
        spans = []
        for quote in item.evidence:
            if item.document is None:
                continue
            start = texts[item.document].find(quote)
            if start == -1:
                raise ValueError(f"{item.id}: an evidence quote is not in this download of the PDFs")
            spans.append(Span(item.document, start, start + len(quote)))
        gold[item.id] = spans
    return gold


def describe(items: Sequence[PracticeItem]) -> dict[str, Any]:
    by_kind = Counter(item.kind for item in items)
    by_split = Counter(item.split for item in items)
    cells = Counter((item.kind, item.split) for item in items)
    return {
        "items": len(items),
        "by_kind": dict(sorted(by_kind.items())),
        "by_split": dict(sorted(by_split.items())),
        "by_kind_and_split": {f"{kind}/{split}": count for (kind, split), count in sorted(cells.items())},
    }


def load_pool(connection: Any) -> list[Passage]:
    rows = connection.execute(
        "SELECT id, document_id, section_path, char_start, char_end, body FROM chunks "
        "WHERE strategy = 'section' AND tokens BETWEEN 120 AND 450 ORDER BY id"
    ).fetchall()
    connection.rollback()
    return [
        Passage(
            chunk_id=int(row[0]),
            document=str(row[1]),
            section_path=str(row[2]),
            char_start=int(row[3]),
            char_end=int(row[4]),
            text=str(row[5]),
        )
        for row in rows
    ]


def main() -> None:
    import json

    from ragbench.config import load_settings
    from ragbench.db import connect
    from ragbench.evalcore import load_eval_set
    from ragbench.models import LlamaEmbedder
    from ragbench.parse import corpus_documents, load_document
    from ragbench.pipeline import load_titles
    from ragbench.teach.harness import make_teacher

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--stats", action="store_true", help="print what teach/practice.yaml holds and stop")
    parser.add_argument("--append", action="store_true", help="a second pass that adds items to the existing file")
    parser.add_argument("--teacher", default="claude", choices=["claude", "scripted"])
    parser.add_argument("--scale", type=float, default=1.0, help="multiply the requested slots per kind")
    parser.add_argument("--effort", default="low")
    parser.add_argument("--workers", type=int, default=4)
    arguments = parser.parse_args()
    if arguments.stats:
        print(json.dumps(describe(load_items()), indent=2))
        return

    settings = load_settings()
    harness = make_teacher(arguments.teacher, run="practice")
    report_path = harness.results_dir / "practice.json"
    existing: list[PracticeItem] = []
    earlier: dict[str, Any] | None = None
    if harness.practice_path.exists():
        if not arguments.append:
            raise SystemExit(f"{harness.practice_path} exists. Add to it with --append, or delete it to start again.")
        if (harness.results_dir / "rounds.jsonl").exists():
            raise SystemExit("coaching has started: the practice set is fixed from the first round on")
        existing = load_items(harness.practice_path)
        earlier = json.loads(report_path.read_text(encoding="utf-8"))
    elif arguments.append:
        raise SystemExit("nothing to append to. Run without --append first.")
    evalset = load_eval_set(settings)
    texts = {document.id: load_document(settings, document).text for document in corpus_documents(settings)}
    evidence = [span for spans in evalset.gold.values() for span in spans]
    slots_per_kind = APPEND_SLOTS if arguments.append else DEFAULT_SLOTS
    wanted = {kind: round(count * arguments.scale) for kind, count in slots_per_kind.items()}
    embedder = LlamaEmbedder(settings.embed_url)
    with connect(settings.database_url) as connection:
        pool = load_pool(connection)
        titles = load_titles(connection)
    passes = 1 if earlier is None else int(earlier.get("passes", 1)) + 1
    slots = plan_slots(
        pool,
        evidence,
        wanted,
        seed=SEED + 100 * (passes - 1),
        first_number=1 + (0 if earlier is None else sum(earlier["requested_slots"].values())),
        taken=frozenset(chunk for item in existing for chunk in item.source_chunks),
    )
    print(f"practice: {len(slots)} slots planned from {len(pool)} section chunks")
    drafts, failed = draft_batches(harness.teacher, slots, titles, arguments.effort, 6000, arguments.workers)
    dropped: Counter[str] = Counter()
    checked: list[tuple[Slot, PracticeItem]] = []
    for slot, draft in sorted(drafts, key=lambda pair: pair[0].number):
        item, reason = check_draft(slot, draft, texts)
        if item is None:
            dropped[str(reason)] += 1
        else:
            checked.append((slot, item))
    vectors = embedder.embed([item.question for _, item in checked]) if checked else []
    evaluation_vectors = embedder.embed([question.question for question in evalset.questions])
    existing_vectors = embedder.embed([item.question for item in existing]) if existing else []
    added = finish(checked, vectors, evaluation_vectors, dropped, existing_vectors)
    kept = [*existing, *added]
    save_items(kept, harness.practice_path)
    requested = Counter(slot.kind for slot in slots)
    if earlier is not None:
        requested.update(earlier["requested_slots"])
        dropped.update(earlier["dropped"])
        failed += int(earlier["calls_failed"])
    report = {
        "passes": passes,
        "requested_slots": dict(requested),
        "calls_failed": failed,
        "drafted": len(drafts) + (0 if earlier is None else int(earlier["drafted"])),
        "kept": describe(kept),
        "dropped": dict(sorted(dropped.items(), key=lambda pair: -pair[1])),
        "similarity_cutoff": SIMILARITY_CUTOFF,
        "duplicate_cutoff": DUPLICATE_CUTOFF,
        "pool_chunks": len(pool),
        "evaluation_evidence_spans_excluded": len(evidence),
    }
    harness.results_dir.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(
        f"practice: this pass kept {len(added)} of {len(drafts)} drafts; the set now holds {len(kept)} items; "
        f"wrote {harness.practice_path} and practice.json; teacher spend so far {harness.teacher.guard.spent():.4f} USD"
    )


if __name__ == "__main__":
    main()
