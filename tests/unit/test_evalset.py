"""The evaluation set file: its schema, its counts, its split, and its quotes against the parsed snapshot."""

from __future__ import annotations

import re
from collections import Counter

import pytest
import yaml

from ragbench.config import load_settings
from ragbench.evalset import (
    ANSWERABLE_KINDS,
    MINIMUM_PER_KIND,
    PARAPHRASE_MAX_OVERLAP,
    QUESTIONS_PATH,
    EvalSetError,
    Question,
    assign_splits,
    contains_expected_fact,
    content_overlap,
    content_words,
    load_questions,
    locate_evidence,
    parse_questions,
)
from ragbench.parse import corpus_documents, file_sha256, load_document

DOCUMENTS = {"bedrock-ug", "bedrock-agentcore-dg"}


@pytest.fixture(scope="module")
def questions() -> list[Question]:
    return load_questions(DOCUMENTS)


def entry(**overrides: object) -> dict[str, object]:
    base: dict[str, object] = {
        "id": "et-001",
        "kind": "exact_term",
        "document": "bedrock-ug",
        "split": "dev",
        "question": "What is X?",
        "evidence": ["X is 5."],
        "must_include": ["5"],
    }
    base.update(overrides)
    return base


# --- schema ---------------------------------------------------------------------------


def test_a_valid_entry_parses() -> None:
    (question,) = parse_questions([entry()], DOCUMENTS)
    assert question.answerable and not question.needs_all_evidence
    assert question.stratum == "exact_term"


@pytest.mark.parametrize(
    ("overrides", "message"),
    [
        ({"id": "ET-1"}, "bad id"),
        ({"kind": "trivia"}, "unknown kind"),
        ({"question": "  "}, "empty question"),
        ({"split": "train"}, "split"),
        ({"document": "s3-guide"}, "unknown document"),
        ({"evidence": []}, "needs evidence"),
        ({"evidence": "X is 5."}, "list of non-empty strings"),
        ({"must_include": []}, "needs must_include"),
        ({"must_include": ["("]}, "not a regular expression"),
        ({"kind": "multi_section"}, "two evidence quotes"),
        ({"subkind": "outside"}, "only unanswerable"),
        ({"kind": "unanswerable", "evidence": [], "must_include": [], "note": "checked"}, "subkind"),
        ({"kind": "unanswerable", "subkind": "outside", "note": "checked"}, "no evidence"),
        ({"kind": "unanswerable", "subkind": "outside", "evidence": [], "must_include": []}, "absence check"),
    ],
)
def test_invalid_entries_are_rejected(overrides: dict[str, object], message: str) -> None:
    with pytest.raises(EvalSetError, match=message):
        parse_questions([entry(**overrides)], DOCUMENTS)


def test_duplicate_ids_are_rejected() -> None:
    with pytest.raises(EvalSetError, match="duplicate"):
        parse_questions([entry(), entry()], DOCUMENTS)


def test_an_unanswerable_entry_needs_no_document() -> None:
    raw = entry(kind="unanswerable", subkind="outside", document=None, evidence=[], must_include=[], note="grep: 0")
    (question,) = parse_questions([raw], DOCUMENTS)
    assert not question.answerable and question.stratum == "unanswerable/outside"


# --- the file ---------------------------------------------------------------------------


def test_the_file_has_the_required_counts(questions: list[Question]) -> None:
    assert len(questions) >= 150
    counts = Counter(question.kind for question in questions)
    for kind, minimum in MINIMUM_PER_KIND.items():
        assert counts[kind] >= minimum, kind
    subkinds = Counter(question.subkind for question in questions if not question.answerable)
    assert subkinds["outside"] == subkinds["near_miss"]  # half plainly outside, half near misses
    for kind in ANSWERABLE_KINDS:
        per_document = Counter(q.document for q in questions if q.kind == kind)
        assert set(per_document) == DOCUMENTS, kind  # every kind draws on both guides


def test_the_split_is_the_hash_rule_and_nothing_else(questions: list[Question]) -> None:
    expected = assign_splits({question.id: question.stratum for question in questions})
    assert {question.id: question.split for question in questions} == expected
    for stratum in {question.stratum for question in questions}:
        members = [question for question in questions if question.stratum == stratum]
        dev = sum(1 for question in members if question.split == "dev")
        assert dev == round(len(members) * 0.4), stratum
    share = sum(1 for question in questions if question.split == "dev") / len(questions)
    assert 0.37 <= share <= 0.43


def test_assign_splits_is_stable_and_depends_only_on_ids() -> None:
    strata = {f"pp-{n:03d}": "paraphrase" for n in range(1, 11)}
    first = assign_splits(strata)
    assert first == assign_splits(dict(reversed(list(strata.items()))))
    assert sum(1 for split in first.values() if split == "dev") == 4
    grown = assign_splits({**strata, "et-001": "exact_term", "et-002": "exact_term"})
    assert {qid: grown[qid] for qid in strata} == first  # another stratum does not move this one


def test_paraphrase_questions_share_few_words_with_their_evidence(questions: list[Question]) -> None:
    overlaps = {q.id: content_overlap(q.question, q.evidence) for q in questions if q.kind == "paraphrase"}
    worst = max(overlaps, key=lambda qid: overlaps[qid])
    assert overlaps[worst] <= PARAPHRASE_MAX_OVERLAP, worst
    # The contrast that makes the kind meaningful: exact-term questions repeat their passage's words.
    exact = [content_overlap(q.question, q.evidence) for q in questions if q.kind == "exact_term"]
    assert sum(exact) / len(exact) > 3 * (sum(overlaps.values()) / len(overlaps))


def test_content_overlap_by_hand() -> None:
    assert content_words("The quotas are increased for running models") == {"quota", "increas", "runn", "model"}
    # Question words: limit, widget, account. The evidence has widget and account (accounts -> account).
    assert (
        content_overlap("What is the limit of widgets in an account?", ("Each of your accounts gets 100 widgets.",))
        == 2 / 3
    )
    assert content_overlap("the of and", ("anything",)) == 0.0


def _identifiers(text: str) -> set[str]:
    """Tokens that look like an API name, a parameter, an IAM action, a header, a flag or a constant."""
    found = set()
    for token in text.split():
        token = token.strip("?,.;()'\"")
        shaped = re.search(r"[a-z][A-Z]|_|:|\*|/|^--|[A-Za-z]-[A-Za-z]+-[A-Za-z]", token)
        if shaped or re.fullmatch(r"[A-Z][A-Z0-9]{2,}", token):
            found.add(token)
    return found


def test_exact_term_questions_are_about_an_identifier(questions: list[Question]) -> None:
    for question in (q for q in questions if q.kind == "exact_term"):
        evidence = " ".join(question.evidence)
        named = _identifiers(question.question)
        assert named or _identifiers(evidence), question.id
    # Most of them name the identifier in the question itself, and it is in the quoted passage.
    direct = [
        q
        for q in questions
        if q.kind == "exact_term" and any(n in " ".join(q.evidence) for n in _identifiers(q.question))
    ]
    assert len(direct) >= 0.7 * sum(1 for q in questions if q.kind == "exact_term")


def test_every_must_include_pattern_is_satisfied_by_the_evidence_itself(questions: list[Question]) -> None:
    for question in (q for q in questions if q.answerable):
        assert contains_expected_fact(" ".join(question.evidence), question.must_include), question.id


def test_contains_expected_fact_needs_every_pattern() -> None:
    assert contains_expected_fact("The default is 24 hours, at most 168.", ("24", "168"))
    assert not contains_expected_fact("The default is 24 hours.", ("24", "168"))
    assert contains_expected_fact("use the ADOT sdk", (r"adot|Open ?Telemetry",))


def test_a_refusal_never_contains_the_expected_fact() -> None:
    yes_or_no = (r"\b(no|not)\b|doesn.t",)
    assert contains_expected_fact("No, it is not available on that endpoint [1].", yes_or_no)
    assert not contains_expected_fact("Not in the documents.", yes_or_no)
    assert not contains_expected_fact("[1] Not in the documents. [2] Not in the documents.", yes_or_no)
    # An answer that goes on after the refusal sentence is judged by what it says.
    assert contains_expected_fact("Not in the documents. [6] The preview does not provide it.", yes_or_no)


def test_unanswerable_notes_record_the_check(questions: list[Question]) -> None:
    for question in (q for q in questions if not q.answerable):
        assert question.note is not None and "Absence check: /" in question.note, question.id
        assert "bedrock-ug:" in question.note and "bedrock-agentcore-dg:" in question.note


def test_ids_carry_the_kind_prefix_and_the_file_is_plain_yaml(questions: list[Question]) -> None:
    prefixes = {
        "exact_term": "et",
        "paraphrase": "pp",
        "multi_section": "ms",
        "cross_lingual": "xl",
        "unanswerable": "un",
    }
    for question in questions:
        assert question.id.startswith(prefixes[question.kind] + "-")
    raw = yaml.safe_load(QUESTIONS_PATH.read_text(encoding="utf-8"))
    assert [item["id"] for item in raw] == [question.id for question in questions]


# --- against the parsed snapshot ------------------------------------------------------------


def _snapshot_texts() -> dict[str, str] | None:
    """Parsed text of the measured snapshot, or None when the PDFs are absent or are a different download."""
    settings = load_settings()
    texts = {}
    for document in corpus_documents(settings):
        path = settings.corpus_dir / document.file_name
        if not path.exists():
            return None
        digest = file_sha256(path)
        if digest != document.sha256:
            return None
        texts[document.id] = load_document(settings, document, digest).text
    return texts


def test_every_quote_is_found_exactly_once_in_the_parsed_snapshot(questions: list[Question]) -> None:
    texts = _snapshot_texts()
    if texts is None:
        pytest.skip("the measured PDF snapshot is not in corpus/ (CI never downloads it); run `make corpus`")
    for question in (q for q in questions if q.answerable):
        assert question.document is not None
        for quote in question.evidence:
            assert texts[question.document].count(quote) == 1, f"{question.id}: {quote[:60]!r}"
        assert locate_evidence(question, texts) is not None
    multi = [q for q in questions if q.kind == "multi_section"]
    assert all(len(locate_evidence(q, texts) or []) >= 2 for q in multi)


def test_locate_evidence_reports_missing_and_repeated_quotes() -> None:
    (question,) = parse_questions([entry()], DOCUMENTS)
    assert locate_evidence(question, {"bedrock-ug": "Intro. X is 5. Outro."}) == [("bedrock-ug", 7, 14)]
    assert locate_evidence(question, {"bedrock-ug": "X was 5."}) is None
    assert locate_evidence(question, {"bedrock-ug": "X is 5. X is 5."}) is None
