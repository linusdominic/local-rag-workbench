"""Practice items: what code accepts from the teacher, and the two exclusions that keep the test split out."""

from __future__ import annotations

from collections import Counter
from pathlib import Path

import pytest

from ragbench.scoring import Span
from ragbench.teach.budget import BudgetGuard, Ledger, Price, PriceTable
from ragbench.teach.practice import (
    SIMILARITY_CUTOFF,
    Passage,
    PracticeItem,
    Slot,
    assign_split,
    check_draft,
    draft_batches,
    excluded,
    find_quote,
    finish,
    load_items,
    locate_gold,
    plan_slots,
    sample_passages,
    save_items,
    shares_run,
    slot_prompt,
    too_similar,
)
from ragbench.teach.schemas import PracticeDraft
from ragbench.teach.scripted import scripted_teacher
from ragbench.teach.teacher import TeacherClient

SENTENCE = "Each job has a timeout, 24 hours by default and up to 168 hours, set with timeoutDurationInHours."
FILLER = (
    "Batch inference lets you send many prompts in one job and collect the results later. "
    "The job reads its input from a bucket and writes its output to another. "
    "You can stop a job that is running, and you can list the jobs of an account. "
    "A job that reaches its timeout is stopped by the service and reported as expired. "
    "Billing follows the tokens that were processed before the job stopped, as described elsewhere."
)
TEXT = f"{FILLER} {SENTENCE} The service validates the input before the job starts running."
OTHER = (
    "Guardrails evaluate both the input of a user and the response of a model against configured policies. "
    "A denied topic is described in natural language and blocked when it is detected in a prompt. "
    "Word filters block profanity and custom words exactly as they are written in the list. "
    "Sensitive information filters can mask or block personal data such as addresses. "
    "Contextual grounding checks compare the response with the source and the query."
)
DOCUMENT = TEXT + "\n\n" + OTHER
TEXTS = {"doc": DOCUMENT, "other": "Nothing about batch jobs here. Zebra stripes are discussed at length."}


def passage(chunk_id: int = 1, text: str = TEXT, start: int = 0, section: str = "Guide > Batch > Timeouts") -> Passage:
    return Passage(chunk_id, "doc", section, start, start + len(text), text)


def draft(**changes: object) -> PracticeDraft:
    base: dict[str, object] = {
        "slot": 1,
        "usable": True,
        "question": "What is the default of timeoutDurationInHours for a job?",
        "evidence": [SENTENCE],
        "must_include": ["24"],
        "model_answer": "The default is 24 hours. [1]",
        "absent_patterns": [],
    }
    base.update(changes)
    return PracticeDraft.model_validate(base)


def slot(kind: str = "exact_term", passages: tuple[Passage, ...] | None = None) -> Slot:
    return Slot(1, kind, (passage(),) if passages is None else passages)


def reason(kind: str = "exact_term", passages: tuple[Passage, ...] | None = None, **changes: object) -> str | None:
    item, why = check_draft(slot(kind, passages), draft(**changes), TEXTS)
    assert (item is None) != (why is None)
    return why


def test_a_good_item_is_kept_with_the_passages_own_text_as_evidence() -> None:
    item, why = check_draft(
        slot(),
        draft(
            evidence=[
                "Each job has a timeout,  24 hours by default\nand up to 168 hours, set with timeoutDurationInHours."
            ]
        ),
        TEXTS,
    )
    assert why is None and item is not None
    assert item.evidence == (SENTENCE,)  # white space repaired from the passage
    assert item.kind == "exact_term" and item.document == "doc" and item.source_chunks == (1,)


def test_evidence_must_be_verbatim_and_unique() -> None:
    assert reason(evidence=["Each job has a timeout of 24 hours by default and up to 168 hours in total."]) == (
        "an evidence quote is not word for word in its passage"
    )
    assert reason(evidence=["a timeout"]) == "an evidence quote is too short or too long"
    twice = {"doc": DOCUMENT + " " + SENTENCE, "other": TEXTS["other"]}
    item, why = check_draft(slot(), draft(), twice)
    assert item is None and why == "an evidence quote is not found exactly once in the parsed text"
    assert reason(evidence=[SENTENCE, SENTENCE]) == "wrong number of evidence quotes"


def test_must_include_has_to_fit_the_model_answer_and_not_the_question() -> None:
    assert reason(must_include=["168"]) == "the model answer does not satisfy must_include"
    assert reason(must_include=["("]) == "a must_include pattern is not a regular expression"
    assert reason(must_include=[]) == "must_include needs one to three patterns"
    assert reason(must_include=["timeoutDurationInHours"], model_answer="Set timeoutDurationInHours. [1]") == (
        "the question already contains the expected fact"
    )
    assert reason(model_answer="The default is 24 hours.") == "the model answer does not cite its passage"
    assert reason(model_answer="The default is 24 hours. [2]") == "the model answer does not cite its passage"
    assert reason(model_answer="Not in the documents.") == "the model answer does not satisfy must_include"


def test_a_question_must_not_copy_the_passage() -> None:
    copied = "Is it true that each job has a timeout, 24 hours by default?"
    assert shares_run(copied, TEXT)
    assert reason(question=copied, must_include=["168"], model_answer="Yes, and up to 168 hours. [1]") == (
        "the question is a near-copy of the passage"
    )
    assert not shares_run("What is the default of timeoutDurationInHours for a job?", TEXT)


def test_the_rules_of_each_kind() -> None:
    assert reason("paraphrase") == "a paraphrase question shares more than 25% of its content words with the evidence"
    plain = "How long may bulk processing run before the service stops it if I change nothing?"
    assert reason("paraphrase", question=plain) is None
    assert (
        reason(question="What is the default limit for a job?")
        == "an exact-term question names no identifier of the passage"
    )
    assert reason("cross_lingual", question="How long can a job run?") == "a cross-lingual question must be in Spanish"
    assert reason("cross_lingual", question="¿Cuánto tiempo puede durar un trabajo por defecto?") is None
    assert reason(usable=False) == "the teacher marked the passage as not usable"
    assert reason(question="Tell me the timeout") == "not a question"


def test_a_multi_section_item_needs_a_quote_from_each_passage_and_both_citations() -> None:
    second = passage(2, OTHER, start=len(TEXT) + 2, section="Guide > Guardrails")
    both = (passage(), second)
    quote = "Word filters block profanity and custom words exactly as they are written in the list."
    good = {
        "question": "What is the default of timeoutDurationInHours, and what do word filters block?",
        "evidence": [SENTENCE, quote],
        "must_include": ["24", "profanity"],
        "model_answer": "The default is 24 hours. [1] Word filters block profanity and custom words. [2]",
    }
    item, why = check_draft(slot("multi_section", both), draft(**good), TEXTS)
    assert why is None and item is not None and item.evidence == (SENTENCE, quote) and item.source_chunks == (1, 2)
    assert reason("multi_section", both, **{**good, "model_answer": "24 hours and profanity. [1]"}) == (
        "a multi-section model answer must cite both passages"
    )
    assert reason("multi_section", both, **{**good, "evidence": [quote, SENTENCE]}) == (
        "an evidence quote is not word for word in its passage"
    )


def test_an_unanswerable_item_is_kept_only_when_its_patterns_match_nothing() -> None:
    fields = {"evidence": [], "must_include": [], "model_answer": "Not in the documents."}
    question = "What is the price of a timeout extension for a job in euros?"
    item, why = check_draft(
        slot("near_miss"), draft(question=question, absent_patterns=["price of a timeout"], **fields), TEXTS
    )
    assert why is None and item is not None
    assert (
        item.kind == "unanswerable" and item.subkind == "near_miss" and item.evidence == () and item.must_include == ()
    )
    assert item.note is not None and "price of a timeout" in item.note
    assert reason("near_miss", question=question, absent_patterns=["zebra stripes"], **fields) == (
        "a search pattern matches in other, so the guides may answer the question"
    )
    assert (
        reason("near_miss", question=question, absent_patterns=[], **fields)
        == "an unanswerable item needs search patterns"
    )
    assert reason("outside", (), question=question, absent_patterns=["("], **fields) == (
        "a search pattern is not a regular expression"
    )
    outside, why = check_draft(
        slot("outside", ()), draft(question=question, absent_patterns=["euros"], **fields), TEXTS
    )
    assert why is None and outside is not None and outside.document is None and outside.subkind == "outside"


# --- the two exclusions ----------------------------------------------------------------------------


def test_a_passage_that_touches_test_evidence_is_never_sampled() -> None:
    quote = Span("doc", 500, 560)
    assert excluded(Span("doc", 0, 501), [quote])  # one character in common
    assert excluded(Span("doc", 559, 900), [quote])
    assert excluded(Span("doc", 510, 520), [quote])  # inside the quote
    assert not excluded(Span("doc", 0, 500), [quote])  # ends where the quote starts
    assert not excluded(Span("doc", 560, 900), [quote])
    assert not excluded(Span("other", 0, 10_000), [quote])  # another document

    pool = [Passage(n, "doc", f"Guide > Section {n}", n * 1000, n * 1000 + len(TEXT), TEXT) for n in range(40)]
    evidence = [
        Span("doc", 5_100, 5_150),
        Span("doc", 17_000 + len(TEXT) - 1, 18_001),
        Span("doc", 30_000 + len(TEXT) - 1, 31_000),
    ]
    chosen = sample_passages(pool, evidence, count=40)
    assert {p.chunk_id for p in chosen} == set(range(40)) - {5, 17, 18, 30}
    slots = plan_slots(pool, evidence, {"exact_term": 10, "paraphrase": 10, "multi_section": 5, "outside": 3})
    used = [p for s in slots for p in s.passages]
    assert used and all(not excluded(p.span, evidence) for p in used)
    assert len({p.chunk_id for p in used}) == len(used)  # no passage is used twice
    assert Counter(s.kind for s in slots)["outside"] == 3
    assert all(len(s.passages) == 2 for s in slots if s.kind == "multi_section")


def test_a_practice_question_too_similar_to_an_evaluation_question_is_dropped() -> None:
    evaluation = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]]
    assert too_similar([0.9, 0.0, 0.435889894], evaluation)  # cosine 0.9 with the first
    assert not too_similar([0.8, 0.0, 0.6], evaluation)  # exactly at the cut-off is kept
    assert not too_similar([0.0, 0.6, 0.8], evaluation)
    assert SIMILARITY_CUTOFF == 0.80

    item = PracticeItem("", "exact_term", None, "doc", "", "Q?", (SENTENCE,), ("24",), "24 [1]", (1,))
    checked = [(Slot(n, "exact_term", (passage(n),)), item) for n in (1, 2, 3, 4)]
    vectors = [[0.95, 0.0, 0.3122499], [0.0, 0.0, 1.0], [0.0, 0.1, 0.99498744], [0.6, 0.0, 0.8]]
    dropped: Counter[str] = Counter()
    kept = finish(checked, vectors, evaluation, dropped)
    assert [k.id for k in kept] == ["pr-et-0002", "pr-et-0004"]  # 1 is near a test question, 3 duplicates 2
    assert sum(dropped.values()) == 2
    assert all(k.split in ("teach", "validation") for k in kept)


def test_the_split_depends_on_the_id_alone() -> None:
    ids = [f"pr-pp-{n:04d}" for n in range(400)]
    splits = [assign_split(i) for i in ids]
    assert splits == [assign_split(i) for i in ids]
    assert 150 < splits.count("validation") < 250


def test_items_round_trip_through_the_file_and_locate_their_gold(tmp_path: Path) -> None:
    items = [
        PracticeItem(
            "pr-et-0001", "exact_term", None, "doc", "teach", "Q one?", (SENTENCE,), ("24",), "24 hours. [1]", (7,)
        ),
        PracticeItem(
            "pr-un-0002",
            "unanswerable",
            "outside",
            None,
            "validation",
            "Q two?",
            (),
            (),
            "Not in the documents.",
            (),
            "checked",
        ),
    ]
    path = tmp_path / "practice.yaml"
    save_items(items, path)
    assert load_items(path) == items
    gold = locate_gold(items, TEXTS)
    start = DOCUMENT.index(SENTENCE)
    assert gold == {"pr-et-0001": [Span("doc", start, start + len(SENTENCE))], "pr-un-0002": []}
    question = items[0].as_question()
    assert question.answerable and question.evidence == (SENTENCE,) and not items[1].as_question().answerable


def test_find_quote_tolerates_white_space_only() -> None:
    assert find_quote("a  timeout,\n24 hours", TEXT) == "a timeout, 24 hours"
    assert find_quote("a timeout; 24 hours", TEXT) is None
    assert find_quote("  ", TEXT) is None


def test_the_scripted_teacher_drafts_items_that_pass_the_checks(tmp_path: Path) -> None:
    price = Price(4.0, 20.0, 0.2, 5.0, 8.0)
    guard = BudgetGuard(Ledger(tmp_path / "ledger.jsonl"), PriceTable("2026-12-01", {"scripted": price}), 1.0, 0.0)
    teacher = TeacherClient(scripted_teacher(), guard, run="test")
    slots = [
        Slot(1, "exact_term", (passage(),)),
        Slot(2, "paraphrase", (passage(),)),
        Slot(3, "outside", ()),
        Slot(4, "cross_lingual", (passage(),)),
    ]
    prompt = slot_prompt(slots, {"doc": "The Guide"})
    assert "SLOT 3 | kind: outside" in prompt and "(no passage)" in prompt and "The Guide" in prompt
    drafts, failed = draft_batches(teacher, slots, {"doc": "The Guide"}, "low", 2000, workers=2)
    assert failed == 0 and len(drafts) == 4
    kept = [check_draft(s, d, TEXTS)[0] for s, d in sorted(drafts, key=lambda pair: pair[0].number)]
    assert [item is not None for item in kept] == [
        False,
        True,
        True,
        True,
    ]  # FILLER's first sentence names no identifier
    assert guard.spent() > 0


@pytest.mark.parametrize("kind", ["near_miss", "outside"])
def test_a_short_search_pattern_is_refused(kind: str) -> None:
    fields = {"evidence": [], "must_include": [], "model_answer": "Not in the documents."}
    passages = (passage(),) if kind == "near_miss" else ()
    assert reason(kind, passages, question="What is the qzx of a job?", absent_patterns=["qzx"], **fields) == (
        "a search pattern is too short to mean anything"
    )


def test_a_second_pass_uses_new_passages_new_numbers_and_no_duplicates() -> None:
    pool = [Passage(n, "doc", f"Guide > Section {n}", n * 1000, n * 1000 + len(TEXT), TEXT) for n in range(30)]
    first = plan_slots(pool, [], {"exact_term": 8, "outside": 2})
    taken = frozenset(p.chunk_id for s in first for p in s.passages)
    second = plan_slots(pool, [], {"paraphrase": 8}, seed=99, first_number=11, taken=taken)
    assert [s.number for s in first] == list(range(1, 11)) and [s.number for s in second] == list(range(11, 19))
    assert not taken & {p.chunk_id for s in second for p in s.passages}

    item = PracticeItem("", "paraphrase", None, "doc", "", "Q?", (SENTENCE,), ("24",), "24 [1]", (1,))
    checked = [(Slot(11, "paraphrase", (passage(11),)), item), (Slot(12, "paraphrase", (passage(12),)), item)]
    dropped: Counter[str] = Counter()
    kept = finish(checked, [[1.0, 0.0], [0.0, 1.0]], [], dropped, existing_vectors=[[0.99, 0.141067]])
    assert [k.id for k in kept] == ["pr-pp-0012"]  # the first one repeats a question the first pass kept
    assert dropped == Counter({"a near-duplicate of another practice question": 1})
