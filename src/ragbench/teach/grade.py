"""A graded score beside the deterministic one, for the two test runs behind the headline.

The deterministic score is strict in one known way: an answer that states the right fact
and cites a different excerpt that also supports it counts as wrong. So the teacher model
also reads every delivered answer to an answerable test question and judges two things:
is the answer correct, and do the excerpts it cites support it.

This is the only place where test questions reach the teacher, and it happens after
teaching has ended: grading refuses to start before the final test run is recorded, and
once grades exist the coaching loop refuses to run. The calls are stateless and blind: an
item does not say which system produced the answer, the items of both systems are mixed
in a seeded random order, and an answer that both systems gave word for word with the
same citations is graded once.

Refusals are not sent: a refused answerable question is wrong and a refused unanswerable
one is right, as in the deterministic score. A delivered answer to an unanswerable
question is wrong without asking.
"""

from __future__ import annotations

import random
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from ragbench.evalset import Question
from ragbench.teach.budget import BudgetExceededError
from ragbench.teach.schemas import GradeBatch
from ragbench.teach.score import rate
from ragbench.teach.teacher import TeacherClient, TeacherError, TeacherRequest

ITEMS_PER_CALL = 8
EXCERPT_CHARS = 2400
SEED = 20261201

SYSTEM = """You grade answers of a question-answering system over two AWS guides (the Amazon Bedrock User Guide and \
the Amazon Bedrock AgentCore Developer Guide). Each item gives a question, the gold evidence quoted from the guides, \
the fact a correct answer has to contain (as patterns), the system's answer, and the text of the excerpts that the \
answer cites. Questions may be in Spanish; a Spanish answer to a Spanish question is expected.

For each item decide two things, independently:
- answer_correct: true when the answer states what the gold evidence says in reply to the question. Wording may \
differ. It is false when the answer is wrong, contradicts the evidence, leaves out the fact asked for, or adds a \
claim that changes the meaning. For a question that needs two facts, both must be there.
- citations_support: true when at least one of the cited excerpts, as given, states the fact that the answer gives. \
The excerpt does not have to be the one the gold evidence comes from. It is false when no excerpt is cited or when \
none of the cited excerpts states that fact.

Judge only from the item. Do not reward an answer for facts you know but that the cited excerpts do not state. \
`note` is at most fifteen words on the reason. Return one grade per item, with the item's number."""


@dataclass(frozen=True)
class GradeItem:
    key: str  # question id, answer and cited chunks: the same key means the same thing to grade
    question_id: str
    question: str
    evidence: tuple[str, ...]
    must_include: tuple[str, ...]
    answer: str
    cited: tuple[tuple[int, str], ...]  # (citation number, excerpt text)


def item_key(row: dict[str, Any]) -> str:
    cited = [row["used_chunks"][n - 1] for n in row["citations"] if 1 <= n <= len(row["used_chunks"])]
    return f"{row['id']}|{row['answer']}|{cited}"


def needs_grading(row: dict[str, Any]) -> bool:
    return row["kind"] != "unanswerable" and row["refused_by"] is None


def build_items(
    runs: Sequence[Sequence[dict[str, Any]]], questions: dict[str, Question], chunk_text: dict[int, str]
) -> list[GradeItem]:
    """The distinct delivered answers to answerable questions over all runs, in a seeded random order."""
    items: dict[str, GradeItem] = {}
    for rows in runs:
        for row in rows:
            if not needs_grading(row):
                continue
            key = item_key(row)
            if key in items:
                continue
            question = questions[row["id"]]
            cited = tuple(
                (n, chunk_text[row["used_chunks"][n - 1]])
                for n in row["citations"]
                if 1 <= n <= len(row["used_chunks"])
            )
            items[key] = GradeItem(
                key=key,
                question_id=question.id,
                question=question.question,
                evidence=question.evidence,
                must_include=question.must_include,
                answer=row["answer"],
                cited=cited,
            )
    ordered = sorted(items.values(), key=lambda item: item.key)
    random.Random(SEED).shuffle(ordered)
    return ordered


def grade_prompt(batch: Sequence[tuple[int, GradeItem]]) -> str:
    parts = [f"Grade these {len(batch)} items."]
    for number, item in batch:
        lines = [f"=== ITEM {number} ===", f"Question: {item.question}"]
        lines.extend(f'Gold evidence: "{quote}"' for quote in item.evidence)
        lines.append("Expected fact (patterns): " + " ; ".join(item.must_include))
        lines.append(f"Answer: {item.answer}")
        if item.cited:
            for citation, text in item.cited:
                clipped = text if len(text) <= EXCERPT_CHARS else text[:EXCERPT_CHARS] + " ..."
                lines.append(f"Cited excerpt [{citation}]:\n{clipped}")
        else:
            lines.append("Cited excerpts: none")
        parts.append("\n".join(lines))
    return "\n\n".join(parts)


def grade_items(
    teacher: TeacherClient, items: Sequence[GradeItem], effort: str = "low"
) -> tuple[dict[str, dict[str, Any]], int]:
    """Grades by item key, and how many items could not be graded (budget, or a failed call)."""
    numbered = list(enumerate(items, start=1))
    grades: dict[str, dict[str, Any]] = {}
    for start in range(0, len(numbered), ITEMS_PER_CALL):
        batch = numbered[start : start + ITEMS_PER_CALL]
        request = TeacherRequest(
            purpose="grade", system=SYSTEM, user=grade_prompt(batch), schema=GradeBatch, max_tokens=4000, effort=effort
        )
        try:
            reply = teacher.ask(request, GradeBatch)
        except BudgetExceededError as error:
            print(f"grade: stopped by the budget guard: {error}")
            break
        except TeacherError as error:
            print(f"grade: a call failed and its items stay ungraded: {error}")
            continue
        by_number = dict(batch)
        for grade in reply.grades:
            if grade.item in by_number:
                grades[by_number[grade.item].key] = {
                    "answer_correct": grade.answer_correct,
                    "citations_support": grade.citations_support,
                    "note": grade.note,
                }
        print(
            f"grade: {min(start + ITEMS_PER_CALL, len(numbered))}/{len(numbered)} items, "
            f"{teacher.guard.spent():.4f} USD"
        )
    return grades, len(items) - len(grades)


def graded_summary(rows: Sequence[dict[str, Any]], grades: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """The graded score of one run. An item without a grade keeps its deterministic verdict and is counted."""
    correct: list[bool] = []
    answer_only: list[bool] = []
    ungraded = 0
    disagreements = {"graded_right_deterministic_wrong": 0, "graded_wrong_deterministic_right": 0}
    for row in rows:
        if row["kind"] == "unanswerable":
            verdict = answer_verdict = row["refused_by"] is not None
        elif row["refused_by"] is not None:
            verdict = answer_verdict = False
        else:
            grade = grades.get(item_key(row))
            if grade is None:
                ungraded += 1
                verdict, answer_verdict = bool(row["correct"]), bool(row["fact_correct"])
            else:
                answer_verdict = bool(grade["answer_correct"])
                verdict = answer_verdict and bool(grade["citations_support"])
                if verdict and not row["correct"]:
                    disagreements["graded_right_deterministic_wrong"] += 1
                if not verdict and row["correct"]:
                    disagreements["graded_wrong_deterministic_right"] += 1
        correct.append(verdict)
        answer_only.append(answer_verdict)
    return {
        "answer_correct_and_citations_support": rate(correct),
        "answer_correct": rate(answer_only),
        "ungraded_items": ungraded,
        **disagreements,
        "per_question": {row["id"]: verdict for row, verdict in zip(rows, correct, strict=True)},
    }
