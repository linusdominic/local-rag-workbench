"""Scripts for the stand-in teacher, so the whole harness can be rehearsed without the API.

The scripted teacher reads the same prompts the real teacher gets and answers them with
fixed rules. Its practice questions are crude and its coaching is a fixed sequence of
edits. It exists to exercise the code paths (the checks, the budget guard, the loop, the
acceptance rule), in tests, in CI and in a rehearsal on the real stack. Nothing it
writes is committed, and no number in results/ comes from it.
"""

from __future__ import annotations

import re

from pydantic import BaseModel

from ragbench.teach.schemas import (
    ExampleDraft,
    Grade,
    GradeBatch,
    InstructionEdit,
    PlaybookEdits,
    PracticeBatch,
    PracticeDraft,
    SwitchEdit,
    VocabularyDraft,
)
from ragbench.teach.teacher import ScriptedTeacher, TeacherRequest

_SLOT = re.compile(r"^=== SLOT (\d+) \| kind: (\w+)", flags=re.MULTILINE)
_SENTENCE = re.compile(r"[A-Z][^.!?\n]{40,280}[.!?]")
_IDENTIFIER = re.compile(r"\b(?:[A-Z][a-z0-9]+[A-Z][A-Za-z0-9]*|[a-z]+[A-Z][A-Za-z0-9]*|[a-z]+_[a-z_]+)\b")
_NUMBER = re.compile(r"\b\d+\b")
_LONG_WORD = re.compile(r"\b[a-z]{7,}\b")


def _unusable(slot: int) -> PracticeDraft:
    return PracticeDraft(
        slot=slot, usable=False, question="", evidence=[], must_include=[], model_answer="", absent_patterns=[]
    )


def _draft(slot: int, kind: str, body: str) -> PracticeDraft:
    if kind in ("near_miss", "outside"):
        return PracticeDraft(
            slot=slot,
            usable=True,
            question=f"What is the zorblax quota number {slot} of the Quuxly service?",
            evidence=[],
            must_include=[],
            model_answer="Not in the documents.",
            absent_patterns=["zorblax", "Quuxly"],
        )
    passages = [
        part.split("\n", 1)[1] for part in re.split(r"^PASSAGE[^\n]*", body, flags=re.MULTILINE)[1:] if "\n" in part
    ]
    quotes = []
    for passage in passages:
        sentence = _SENTENCE.search(passage)
        if sentence is None:
            return _unusable(slot)
        quotes.append(sentence.group(0))
    if not quotes:
        return _unusable(slot)
    first = quotes[0]
    fact = _NUMBER.search(first) or _LONG_WORD.search(first)
    if fact is None:
        return _unusable(slot)
    identifier = _IDENTIFIER.search(first)
    if kind == "exact_term":
        if identifier is None or identifier.group(0) == fact.group(0):
            return _unusable(slot)
        question = f"What should I know about {identifier.group(0)}?"
    elif kind == "cross_lingual":
        question = f"¿Qué dice la guía para el caso número {slot}?"
    elif kind == "multi_section":
        question = f"Which two facts belong together in case {slot}?"
    else:
        question = f"Which rule applies in case {slot}?"
    answer = " ".join(f"{quote} [{number}]" for number, quote in enumerate(quotes, start=1))
    return PracticeDraft(
        slot=slot,
        usable=True,
        question=question,
        evidence=quotes,
        must_include=[re.escape(fact.group(0))],
        model_answer=answer,
        absent_patterns=[],
    )


def practice_script(request: TeacherRequest) -> BaseModel:
    marks = list(_SLOT.finditer(request.user))
    items = []
    for position, mark in enumerate(marks):
        end = marks[position + 1].start() if position + 1 < len(marks) else len(request.user)
        items.append(_draft(int(mark.group(1)), mark.group(2), request.user[mark.end() : end]))
    return PracticeBatch(items=items)


def _edits(**changes: object) -> PlaybookEdits:
    base: dict[str, object] = {
        "diagnosis": "scripted edit",
        "switches": [],
        "instructions": [],
        "examples_per_question": None,
        "add_examples": [],
        "remove_examples": [],
        "add_vocabulary": [],
        "remove_vocabulary": [],
    }
    base.update(changes)
    return PlaybookEdits.model_validate(base)


# What the scripted teacher proposes for each scope, in the order the scope comes up again.
SCRIPTED_EDITS = {
    "answer procedure": [
        _edits(
            diagnosis="The student cites the wrong excerpt: let it quote first.",
            switches=[SwitchEdit(name="quote_first", on=True, reason="tie the citation to the copied sentence")],
        ),
    ],
    "search": [
        _edits(
            diagnosis="Questions use other words than the guides: rewrite the query.",
            switches=[SwitchEdit(name="rewrite", on=True, reason="search in the guides' vocabulary")],
            add_vocabulary=[
                VocabularyDraft(user_says="bulk processing", guide_says="batch inference", reason="seen in a miss")
            ],
        ),
        _edits(
            diagnosis="Search once more before refusing.",
            switches=[SwitchEdit(name="second_try", on=True, reason="some refusals are retrieval misses")],
            instructions=[
                InstructionEdit(
                    target="second_try",
                    text="The first search found nothing. Write one different search query in English.",
                    reason="shorter",
                )
            ],
        ),
    ],
    "worked examples": [
        _edits(
            diagnosis="Show the student one worked example.",
            examples_per_question=1,
            add_examples=[
                ExampleDraft(
                    id="timeout",
                    question="How long can a batch job run by default?",
                    excerpts=["Each job has a timeout, 24 hours by default and up to 168 hours."],
                    quotes=["Each job has a timeout, 24 hours by default and up to 168 hours."],
                    answer="A batch job runs for at most 24 hours by default. [1]",
                    reason="a plain answer with its quote",
                )
            ],
        ),
    ],
    "answer wording": [
        _edits(
            diagnosis="Tell the student to keep identifiers as written.",
            instructions=[
                InstructionEdit(
                    target="answer",
                    text="Answer only from the numbered excerpts. Keep names and numbers exactly as they are written.",
                    reason="exact terms",
                ),
                # Outside the scope on purpose: the loop has to drop it.
                InstructionEdit(target="rewrite", text="Name the feature.", reason="not in this round's scope"),
            ],
        ),
    ],
}
_SCOPE = re.compile(r"^THIS ROUND'S SCOPE: ([a-z ]+)\.", flags=re.MULTILINE)


class _CoachScript:
    """Reads the round's scope from the prompt and answers with the next scripted edit for that scope."""

    def __init__(self) -> None:
        self.seen: dict[str, int] = {}

    def __call__(self, request: TeacherRequest) -> BaseModel:
        match = _SCOPE.search(request.user)
        scope = match.group(1) if match else "answer procedure"
        options = SCRIPTED_EDITS[scope]
        turn = self.seen.get(scope, 0)
        self.seen[scope] = turn + 1
        return options[turn % len(options)]


def grade_script(request: TeacherRequest) -> BaseModel:
    items = [int(number) for number in re.findall(r"^=== ITEM (\d+) ===", request.user, flags=re.MULTILINE)]
    return GradeBatch(
        grades=[Grade(item=n, answer_correct=True, citations_support=True, note="scripted") for n in items]
    )


def scripted_teacher() -> ScriptedTeacher:
    return ScriptedTeacher({"practice": practice_script, "coach": _CoachScript(), "grade": grade_script})
