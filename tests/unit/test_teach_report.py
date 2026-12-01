"""The test-run bookkeeping, the graded score and the report, on small made-up runs."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest

from ragbench.evalset import Question
from ragbench.teach.budget import BudgetGuard, Ledger, Price, PriceTable
from ragbench.teach.grade import build_items, grade_items, grade_prompt, graded_summary, item_key
from ragbench.teach.playbook import Example, Playbook, RetrievalSettings, Step
from ragbench.teach.report import bounds_sentence, write_report
from ragbench.teach.runner import outcome_from_row
from ragbench.teach.score import paired, summarize
from ragbench.teach.scripted import scripted_teacher
from ragbench.teach.teacher import TeacherClient
from ragbench.teach.testrun import ablated, cost_summary


def make_row(qid: str, kind: str, answer: str, **changes: Any) -> dict[str, Any]:
    refused = answer == "Not in the documents."
    base: dict[str, Any] = {
        "id": qid,
        "kind": kind,
        "subkind": None,
        "answer": answer,
        "refused_by": "model" if refused else None,
        "citations": [] if refused else [1],
        "flagged": False,
        "contains_fact": not refused and kind != "unanswerable",
        "cited_covering": not refused and kind != "unanswerable",
        "evidence_in_front": kind != "unanswerable",
        "evidence_rank": 1 if kind != "unanswerable" else None,
        "student_calls": 0 if refused else 1,
        "prompt_tokens": 2000,
        "answer_prompt_tokens": 2000,
        "completion_tokens": 20,
        "timings_ms": {"embed": 20.0, "search": 100.0, "rerank": 2800.0, "generate": 2000.0},
        "total_ms": 4920.0,
        "queries": [],
        "quotes": [],
        "examples_used": [],
        "used_chunks": [11, 12],
    }
    base.update(changes)
    outcome = outcome_from_row(base)
    base["correct"], base["fact_correct"] = outcome.correct, outcome.fact_correct
    return base


BASELINE = [
    make_row("q1", "exact_term", "It is 24 hours. [1]"),
    make_row("q2", "paraphrase", "It is 7 days. [2]", citations=[2], cited_covering=False),
    make_row("q3", "paraphrase", "Not in the documents."),
    make_row("u1", "unanswerable", "Paris. [1]"),
]
FINAL = [
    make_row("q1", "exact_term", "It is 24 hours. [1]"),
    make_row("q2", "paraphrase", "It is 7 days. [1]", student_calls=2, total_ms=7000.0),
    make_row("q3", "paraphrase", "It is 3 retries. [1]", contains_fact=False, student_calls=3, total_ms=9000.0),
    make_row("u1", "unanswerable", "Not in the documents."),
]
QUESTIONS = {
    qid: Question(qid, kind, None, "doc", "test", f"Question {qid}?", (f"evidence of {qid}",), ("24",), None)
    for qid, kind in (("q1", "exact_term"), ("q2", "paraphrase"), ("q3", "paraphrase"))
}
CHUNKS = {11: "Excerpt eleven says 24 hours.", 12: "Excerpt twelve says 7 days."}


def test_ablations_remove_one_part_of_the_playbook() -> None:
    example = Example("e", "Q?", ("Text here.",), ("Text here.",), "A. [1]")
    full = Playbook(
        version="v005",
        retrieval=RetrievalSettings(final_k=8),
        answer_instructions="Do this.",
        quote_first=True,
        examples_per_question=2,
        examples=(example,),
        rewrite=Step(True, "Rewrite."),
        second_try=Step(True),
        hypothetical_passage=True,
    )
    no_search = ablated(full, "no-search-steps")
    assert no_search.search_steps_on == [] and not no_search.hypothetical_passage
    assert not ablated(Playbook(version="v001", rerank_with_rewrite=True), "no-search-steps").rerank_with_rewrite
    assert no_search.quote_first and no_search.answer_instructions == "Do this." and no_search.retrieval.final_k == 8
    no_answer = ablated(full, "no-answer-playbook")
    assert not no_answer.teaches_answer and no_answer.search_steps_on == ["rewrite", "second_try"]
    settings_only = ablated(full, "settings-only")
    assert settings_only == Playbook(version="v005", retrieval=RetrievalSettings(final_k=8))
    with pytest.raises(KeyError):
        ablated(full, "something-else")


def test_cost_summary_by_hand() -> None:
    cost = cost_summary(FINAL)
    assert cost["student_calls_per_question"] == pytest.approx((1 + 2 + 3 + 0) / 4)
    assert cost["latency_ms"]["p50"] == pytest.approx((4920.0 + 7000.0) / 2)
    assert cost["mean_latency_ms"] == pytest.approx((4920.0 * 2 + 7000.0 + 9000.0) / 4)
    assert cost["answer_prompt_tokens"]["mean"] == 2000.0
    assert cost["mean_ms_by_stage"]["rerank"] == 2800.0


def test_only_delivered_answers_to_answerable_questions_are_graded_once_and_blind() -> None:
    items = build_items([BASELINE, FINAL], QUESTIONS, CHUNKS)
    # q1 has the same answer and citation in both runs: one item. q2 differs in its citation: two.
    # q3 was refused in the baseline: only the final answer. u1 is unanswerable: never sent.
    assert sorted(item.question_id for item in items) == ["q1", "q2", "q2", "q3"]
    assert items == build_items([FINAL, BASELINE], QUESTIONS, CHUNKS)  # the order does not tell the runs apart
    prompt = grade_prompt(list(enumerate(items, start=1)))
    assert "baseline" not in prompt.lower() and "final" not in prompt.lower() and "taught" not in prompt.lower()
    assert "=== ITEM 4 ===" in prompt and "Cited excerpt [2]:\nExcerpt twelve says 7 days." in prompt
    assert 'Gold evidence: "evidence of q2"' in prompt


def test_graded_summary_by_hand(tmp_path: Path) -> None:
    grades = {
        item_key(BASELINE[0]): {"answer_correct": True, "citations_support": True, "note": ""},
        item_key(BASELINE[1]): {
            "answer_correct": True,
            "citations_support": True,
            "note": "another excerpt supports it",
        },
        item_key(FINAL[1]): {"answer_correct": True, "citations_support": True, "note": ""},
        item_key(FINAL[2]): {"answer_correct": False, "citations_support": False, "note": ""},
    }
    before = graded_summary(BASELINE, grades)
    # q1 right; q2 right for the grader although its citation does not cover the gold quote; q3 refused; u1 answered
    assert before["answer_correct_and_citations_support"]["count"] == 2
    assert before["graded_right_deterministic_wrong"] == 1 and before["graded_wrong_deterministic_right"] == 0
    assert before["per_question"] == {"q1": True, "q2": True, "q3": False, "u1": False}
    after = graded_summary(FINAL, grades)
    assert after["answer_correct_and_citations_support"]["count"] == 3 and after["ungraded_items"] == 0
    missing = graded_summary(FINAL, {})
    assert missing["ungraded_items"] == 3 and missing["answer_correct_and_citations_support"]["count"] == 3

    price = PriceTable("2026-12-01", {"scripted": Price(4.0, 20.0, 0.2, 5.0, 8.0)})
    guard = BudgetGuard(Ledger(tmp_path / "ledger.jsonl"), price, 1.0, 0.5)
    scripted, ungraded = grade_items(
        TeacherClient(scripted_teacher(), guard, "test"), build_items([BASELINE, FINAL], QUESTIONS, CHUNKS)
    )
    assert ungraded == 0 and len(scripted) == 4 and all(grade["answer_correct"] for grade in scripted.values())
    assert [entry.purpose for entry in guard.ledger.entries()] == ["grade"]


def test_the_report_is_written_from_the_numbers(tmp_path: Path) -> None:
    def run(rows: list[dict[str, Any]], playbook: str) -> dict[str, Any]:
        return {
            "generated": "2026-12-01T00:00:00Z",
            "playbook": playbook,
            "seconds": 10.0,
            "summary": summarize([outcome_from_row(r) for r in rows]),
            "cost": cost_summary(rows),
            "reruns": [],
        }

    report: dict[str, Any] = {
        "generated": "2026-12-01T01:00:00Z",
        "machine": None,
        "teacher": {"name": "Claude Opus 5.5", "model": "claude-opus-5-5"},
        "student": "a small model",
        "target_accuracy": 0.9,
        "test": {
            "baseline": run(BASELINE, "none"),
            "final": run(FINAL, "v002"),
            "paired": paired([outcome_from_row(r) for r in BASELINE], [outcome_from_row(r) for r in FINAL]),
            "final_failures": {"evidence in front, expected fact missing from the answer": 1},
            "ablations": {},
        },
        "graded": None,
        "playbook": {
            "version": "v002",
            "retrieval": "section, hybrid, rerank",
            "search_steps": ["rewrite"],
            "hypothetical_passage": False,
            "quote_first": True,
            "verify": False,
            "examples": 3,
            "examples_per_question": 1,
            "vocabulary_notes": 2,
        },
        "rounds": [
            {
                "round": 1,
                "kind": "coach",
                "status": "accepted",
                "from_version": "v000",
                "version": "v001",
                "edit_summary": ["quote_first on (reason)"],
                "diagnosis": "",
                "edits_dropped": ["instructions for rewrite: 300 tokens, the bound is 200"],
                "validation_before": {"correct": 50, "questions": 126},
                "validation_after": {"correct": 60, "questions": 126},
                "teacher_cost_usd": 0.31,
            }
        ],
        "stopped": {"reason": "round limit reached: 1 coaching rounds"},
        "settings": None,
        "practice": None,
        "spend": {
            "total_usd": 3.21,
            "by_purpose_usd": {"coach": 0.31, "practice": 2.9},
            "calls": 72,
            "input_tokens": 1000,
            "cache_read_tokens": 100,
            "output_tokens": 500,
            "cap_usd": 10.0,
            "grading_reserve_usd": 1.5,
            "prices_read_on": "2026-12-01",
            "prices_usd_per_million_tokens": {
                "input": 4.0,
                "output": 20.0,
                "cache_read": 0.2,
                "cache_write_5m": 5.0,
                "cache_write_1h": 8.0,
            },
        },
    }
    sentence = bounds_sentence(report)
    assert "3 of 4 (75.0%)" in sentence and "is below the target of 90.0%" in sentence
    assert "3 of 3 (100.0%) of the answerable questions" in sentence
    path = tmp_path / "report.md"
    write_report(report, path)
    text = path.read_text()
    assert "| all questions | 1 of 4 (25.0%) |" in text and "| 3 of 4 (75.0%) |" in text
    assert "2 are correct only after teaching and 0 only before" in text
    assert "| 1 | any | v000 | quote_first on | 50 of 126 | 60 of 126 | accepted as v001 | 0.3100 |" in text
    assert "Of 1 coaching rounds 1 were accepted, 0 rejected." in text
    assert "The first form of the loop" not in text
    assert "Round 1, edits dropped by code: instructions for rewrite" in text
    assert "| total | 3.2100 |" in text and "Claude Opus 5.5 (`claude-opus-5-5`)" in text
    assert "## 10." not in text and "graded by the teacher" not in text
