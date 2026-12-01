"""The shapes the teacher has to answer in. Each is sent to the API as a JSON schema.

Every object forbids extra properties, which structured outputs require. Bounds on
lengths and counts are not part of these schemas, because the API does not enforce
them; code checks them afterwards (practice.py, playbook.py).
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, ConfigDict


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --- the practice set ------------------------------------------------------------------


class PracticeDraft(Strict):
    slot: int
    usable: bool
    question: str
    evidence: list[str]
    must_include: list[str]
    model_answer: str
    absent_patterns: list[str]


class PracticeBatch(Strict):
    items: list[PracticeDraft]


# --- one coaching round ----------------------------------------------------------------

SwitchName = Literal[
    "rewrite",
    "rerank_with_rewrite",
    "multi_query",
    "hypothetical_passage",
    "decompose",
    "second_try",
    "quote_first",
    "cite_by_reranker",
    "verify",
]
InstructionTarget = Literal["answer", "answer_reminder", "rewrite", "multi_query", "decompose", "second_try", "verify"]


class SwitchEdit(Strict):
    name: SwitchName
    on: bool
    reason: str


class InstructionEdit(Strict):
    target: InstructionTarget
    text: str
    reason: str


class ExampleDraft(Strict):
    id: str
    question: str
    excerpts: list[str]
    quotes: list[str]
    answer: str
    reason: str


class VocabularyDraft(Strict):
    user_says: str
    guide_says: str
    reason: str


class Removal(Strict):
    key: str
    reason: str


class PlaybookEdits(Strict):
    diagnosis: str
    switches: list[SwitchEdit]
    instructions: list[InstructionEdit]
    examples_per_question: int | None
    add_examples: list[ExampleDraft]
    remove_examples: list[Removal]
    add_vocabulary: list[VocabularyDraft]
    remove_vocabulary: list[Removal]


# --- grading the final answers ----------------------------------------------------------


class Grade(Strict):
    item: int
    answer_correct: bool
    citations_support: bool
    note: str


class GradeBatch(Strict):
    grades: list[Grade]
