"""The evaluation set: schema, loading, and the rule that assigns the dev/test split."""

from __future__ import annotations

import hashlib
import re
from collections import defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from ragbench.answer import is_refusal
from ragbench.config import ROOT

QUESTIONS_PATH = ROOT / "eval" / "questions.yaml"

ANSWERABLE_KINDS = ("exact_term", "paraphrase", "multi_section", "cross_lingual")
KINDS = (*ANSWERABLE_KINDS, "unanswerable")
UNANSWERABLE_SUBKINDS = ("outside", "near_miss")
MINIMUM_PER_KIND = {"exact_term": 40, "paraphrase": 50, "multi_section": 15, "cross_lingual": 20, "unanswerable": 30}
DEV_SHARE = 0.4


@dataclass(frozen=True)
class Question:
    id: str
    kind: str
    subkind: str | None
    document: str | None
    split: str
    question: str
    evidence: tuple[str, ...]
    must_include: tuple[str, ...]
    note: str | None

    @property
    def answerable(self) -> bool:
        return self.kind != "unanswerable"

    @property
    def stratum(self) -> str:
        return self.kind if self.subkind is None else f"{self.kind}/{self.subkind}"

    @property
    def needs_all_evidence(self) -> bool:
        return self.kind == "multi_section"


class EvalSetError(ValueError):
    pass


def _strings(entry: dict[str, Any], key: str) -> tuple[str, ...]:
    value = entry.get(key, [])
    if not isinstance(value, list) or not all(isinstance(item, str) and item for item in value):
        raise EvalSetError(f"{entry.get('id')}: {key} must be a list of non-empty strings")
    return tuple(value)


def parse_questions(raw: Any, documents: set[str]) -> list[Question]:
    """Validate the YAML structure. Raises EvalSetError with the id of the first bad entry."""
    if not isinstance(raw, list):
        raise EvalSetError("the file must be a list of questions")
    questions: list[Question] = []
    seen: set[str] = set()
    for entry in raw:
        if not isinstance(entry, dict):
            raise EvalSetError("every entry must be a mapping")
        qid = entry.get("id")
        if not isinstance(qid, str) or not re.fullmatch(r"[a-z]{2}-\d{3}", qid):
            raise EvalSetError(f"bad id: {qid!r}")
        if qid in seen:
            raise EvalSetError(f"{qid}: duplicate id")
        seen.add(qid)
        kind = entry.get("kind")
        if kind not in KINDS:
            raise EvalSetError(f"{qid}: unknown kind {kind!r}")
        text = entry.get("question")
        if not isinstance(text, str) or not text.strip():
            raise EvalSetError(f"{qid}: empty question")
        if entry.get("split") not in {"dev", "test"}:
            raise EvalSetError(f"{qid}: split must be dev or test")
        evidence = _strings(entry, "evidence")
        must_include = _strings(entry, "must_include")
        document = entry.get("document")
        subkind = entry.get("subkind")
        note = entry.get("note")
        if kind == "unanswerable":
            if subkind not in UNANSWERABLE_SUBKINDS:
                raise EvalSetError(f"{qid}: an unanswerable question needs subkind outside or near_miss")
            if evidence or must_include:
                raise EvalSetError(f"{qid}: an unanswerable question has no evidence and no must_include")
            if not isinstance(note, str) or not note.strip():
                raise EvalSetError(f"{qid}: an unanswerable question records the absence check in note")
            if document is not None and document not in documents:
                raise EvalSetError(f"{qid}: unknown document {document!r}")
        else:
            if subkind is not None:
                raise EvalSetError(f"{qid}: only unanswerable questions have a subkind")
            if document not in documents:
                raise EvalSetError(f"{qid}: unknown document {document!r}")
            if not evidence:
                raise EvalSetError(f"{qid}: an answerable question needs evidence")
            if kind == "multi_section" and len(evidence) < 2:
                raise EvalSetError(f"{qid}: a multi_section question needs two evidence quotes")
            if not must_include:
                raise EvalSetError(f"{qid}: an answerable question needs must_include")
            for pattern in must_include:
                try:
                    re.compile(pattern)
                except re.error as error:
                    raise EvalSetError(f"{qid}: must_include {pattern!r} is not a regular expression") from error
        questions.append(
            Question(
                id=qid,
                kind=kind,
                subkind=subkind,
                document=document,
                split=entry["split"],
                question=text.strip(),
                evidence=evidence,
                must_include=must_include,
                note=note.strip() if isinstance(note, str) else None,
            )
        )
    return questions


def load_questions(documents: set[str], path: Path = QUESTIONS_PATH) -> list[Question]:
    return parse_questions(yaml.safe_load(path.read_text(encoding="utf-8")), documents)


def assign_splits(strata: dict[str, str]) -> dict[str, str]:
    """Map id -> 'dev' or 'test' from ids and their stratum alone.

    Within each stratum the ids are ordered by the SHA-256 of the id and the first 40%
    (rounded) become dev. Nothing about the question text or any result is an input.
    """
    by_stratum: dict[str, list[str]] = defaultdict(list)
    for qid, stratum in strata.items():
        by_stratum[stratum].append(qid)
    splits: dict[str, str] = {}
    for ids in by_stratum.values():
        ordered = sorted(ids, key=lambda qid: hashlib.sha256(qid.encode()).hexdigest())
        dev_count = round(len(ordered) * DEV_SHARE)
        for position, qid in enumerate(ordered):
            splits[qid] = "dev" if position < dev_count else "test"
    return splits


def contains_expected_fact(answer: str, must_include: tuple[str, ...]) -> bool:
    """Every must_include pattern is found in the answer, ignoring case. A refusal never contains the fact.

    Without the second rule the refusal sentence "Not in the documents." would satisfy
    the pattern of every question whose expected answer is "no" or "not".
    """
    if is_refusal(answer):
        return False
    return all(re.search(pattern, answer, flags=re.IGNORECASE) for pattern in must_include)


# --- the paraphrase check -------------------------------------------------------------

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP_WORDS = frozenset(
    {
        "a",
        "about",
        "after",
        "all",
        "also",
        "an",
        "and",
        "any",
        "are",
        "as",
        "at",
        "be",
        "been",
        "before",
        "between",
        "both",
        "but",
        "by",
        "can",
        "could",
        "do",
        "does",
        "each",
        "for",
        "from",
        "get",
        "had",
        "has",
        "have",
        "how",
        "if",
        "in",
        "into",
        "is",
        "it",
        "its",
        "may",
        "might",
        "more",
        "most",
        "must",
        "my",
        "need",
        "needs",
        "new",
        "no",
        "not",
        "of",
        "on",
        "once",
        "one",
        "only",
        "or",
        "other",
        "our",
        "out",
        "over",
        "same",
        "should",
        "so",
        "some",
        "such",
        "than",
        "that",
        "the",
        "their",
        "them",
        "then",
        "there",
        "these",
        "they",
        "this",
        "those",
        "through",
        "to",
        "too",
        "under",
        "up",
        "use",
        "used",
        "using",
        "was",
        "were",
        "what",
        "when",
        "where",
        "which",
        "while",
        "who",
        "why",
        "will",
        "with",
        "without",
        "would",
        "you",
        "your",
    }
)
PARAPHRASE_MAX_OVERLAP = 0.25


def content_words(text: str) -> set[str]:
    """Lower-cased words of three letters or more, without stop words, cut to a crude stem."""
    words = set()
    for token in _TOKEN.findall(text.lower()):
        if len(token) < 3 or token in _STOP_WORDS:
            continue
        for suffix in ("ing", "ed", "es", "s"):
            if token.endswith(suffix) and len(token) - len(suffix) >= 3:
                token = token[: -len(suffix)]
                break
        words.add(token)
    return words


def content_overlap(question: str, evidence: tuple[str, ...]) -> float:
    """Share of the question's content words that also occur in its evidence quotes."""
    asked = content_words(question)
    if not asked:
        return 0.0
    return len(asked & content_words(" ".join(evidence))) / len(asked)


# --- evidence quotes to character spans -------------------------------------------------


def locate_evidence(question: Question, texts: dict[str, str]) -> list[tuple[str, int, int]] | None:
    """(document, start, end) of every evidence quote, or None when a quote is not found exactly once.

    On the measured snapshot every quote is found once (a unit test checks it). On a
    newer download of the PDFs some sentences will have changed; those questions are
    skipped by the evaluation and counted.
    """
    if question.document is None:
        return []
    text = texts[question.document]
    spans = []
    for quote in question.evidence:
        first = text.find(quote)
        if first == -1 or text.find(quote, first + 1) != -1:
            return None
        spans.append((question.document, first, first + len(quote)))
    return spans


def main() -> None:
    """Print what the question file holds: counts per kind and split, and the word overlap per kind."""
    from collections import Counter

    from ragbench.config import load_settings
    from ragbench.parse import corpus_documents

    questions = load_questions({document.id for document in corpus_documents(load_settings())})
    counts = Counter((question.kind, question.split) for question in questions)
    print(f"{len(questions)} questions")
    for kind in KINDS:
        members = [question for question in questions if question.kind == kind]
        line = f"  {kind:<14} {len(members):>3}  dev {counts[(kind, 'dev')]:>2}  test {counts[(kind, 'test')]:>2}"
        if kind != "unanswerable":
            overlaps = [content_overlap(question.question, question.evidence) for question in members]
            line += f"  mean share of question words found in the evidence {sum(overlaps) / len(overlaps):.2f}"
        else:
            subkinds = Counter(question.subkind for question in members)
            line += f"  outside {subkinds['outside']}, near_miss {subkinds['near_miss']}"
        print(line)
    dev = sum(1 for question in questions if question.split == "dev")
    print(f"  dev {dev}, test {len(questions) - dev}")


if __name__ == "__main__":
    main()
