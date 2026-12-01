"""The coaching loop with the scripted teacher and a stand-in student: what is accepted, logged and shown."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from ragbench.answer import check_answer
from ragbench.evalset import Question
from ragbench.pipeline import RetrievalConfig
from ragbench.retrieval import Candidate
from ragbench.teach import playbook as playbooks
from ragbench.teach.budget import BudgetGuard, Ledger, Price, PriceTable
from ragbench.teach.harness import Harness
from ragbench.teach.loop import (
    ROTATION,
    SCOPES,
    LoopConfig,
    append_note,
    base_playbook,
    failure_type,
    read_rounds,
    recheck_excerpts,
    render_failure,
    restrict,
    run_rounds,
    sample_failures,
    scope_of,
    settings_round,
)
from ragbench.teach.playbook import Playbook, RetrievalSettings, word_tokens
from ragbench.teach.practice import PracticeItem
from ragbench.teach.runner import Ran
from ragbench.teach.schemas import PlaybookEdits
from ragbench.teach.score import Outcome
from ragbench.teach.scripted import scripted_teacher
from ragbench.teach.student import QueryRun, StudentCall, TaughtResult
from ragbench.teach.teacher import TeacherClient
from ragbench.tuned import Tuned

PRICES = PriceTable("2026-12-01", {"scripted": Price(4.0, 20.0, 0.2, 5.0, 8.0)})
QUOTE = "Each job of kind {n} has a timeout, 24 hours by default and up to 168 hours."


def items() -> list[PracticeItem]:
    made = []
    for n in range(10):
        split = "teach" if n < 4 else "validation"
        word = "TEACHWORD" if split == "teach" else "HELDOUTWORD"
        made.append(
            PracticeItem(
                id=f"pr-pp-{n:04d}",
                kind="paraphrase",
                subkind=None,
                document="doc",
                split=split,
                question=f"How long may {word} number {n} run?",
                evidence=(QUOTE.format(n=n),),
                must_include=("24",),
                model_answer="24 hours by default. [1]",
                source_chunks=(n,),
            )
        )
    made.append(
        PracticeItem(
            "pr-un-0010",
            "unanswerable",
            "outside",
            None,
            "validation",
            "What does HELDOUTWORD cost on Mars?",
            (),
            (),
            "Not in the documents.",
            (),
        )
    )
    return made


def chunk(n: int, body: str) -> Candidate:
    return Candidate(
        n, "doc", "section", n, "Guide > Jobs", 1, 1, 0, 10, "", body, 20, 1, 0.5, None, None, 1, None, 1, 2.0
    )


def ran(question: Question, playbook: Playbook, correct: bool) -> Ran:
    answer = "24 hours by default. [1]" if question.answerable else ("Not in the documents." if correct else "42. [1]")
    used = [chunk(1, QUOTE.format(n=int(question.id[-1])) if question.answerable else "Something else entirely.")]
    result = TaughtResult(
        question=question.question,
        playbook=playbook.version,
        answer=answer,
        refused_by="model" if (not question.answerable and correct) else None,
        checks=check_answer(answer, 1),
        used=used,
        ranked=used,
        config=RetrievalConfig(),
        decision=None,
        queries=[
            QueryRun("question", question.question, "hybrid", 1),
            QueryRun("rewrite", "job timeout default", "hybrid", 1),
        ],
        calls=[StudentCall("answer", [], "Quote: x\nAnswer: 24 hours [3]", 100, 10, 5.0)],
    )
    outcome = Outcome(
        question.id,
        question.kind,
        question.answerable,
        refused=result.refused_by is not None,
        contains_fact=question.answerable,
        cited_covering=question.answerable and correct,
        flagged=False,
        evidence_in_front=question.answerable,
    )
    return Ran(question, result, outcome, evidence_rank=1 if question.answerable else None)


class FakeStudent:
    """Gets the first k questions of any list right, where k depends on what the playbook switches on."""

    def __init__(self) -> None:
        self.evaluated: list[tuple[str, int]] = []

    @staticmethod
    def right(playbook: Playbook) -> int:
        k = 2
        if playbook.quote_first:
            k += 2
        if playbook.rewrite.enabled:
            k -= 1  # a regression
        if playbook.second_try.enabled:
            k += 1
        if playbook.retrieval.final_k == 8:
            k += 1
        return k  # worked examples change nothing: a tie

    def __call__(self, playbook: Playbook, questions: Sequence[Question]) -> list[Ran]:
        self.evaluated.append((playbook.version, len(questions)))
        k = self.right(playbook)
        return [ran(question, playbook, position < k) for position, question in enumerate(questions)]


def harness(tmp_path: Path, cap: float = 5.0) -> Harness:
    guard = BudgetGuard(Ledger(tmp_path / "ledger.jsonl"), PRICES, cap_usd=cap, grading_reserve_usd=0.0)
    made = Harness(
        teacher=TeacherClient(scripted_teacher(), guard, run="test"),
        scripted=True,
        results_dir=tmp_path / "results",
        practice_path=tmp_path / "practice.yaml",
        playbook_dir=tmp_path / "playbooks",
    )
    playbooks.save(base_playbook(Tuned(True, 256, 50, 5, 10, {"section/hybrid/rerank": -5.7})), made.playbook_dir)
    return made


def test_rounds_are_accepted_or_rejected_by_validation_and_all_of_them_are_logged(tmp_path: Path) -> None:
    made = harness(tmp_path)
    student = FakeStudent()
    reason = run_rounds(made, student, items(), word_tokens, LoopConfig(max_rounds=5, batch_size=6), say=lambda _: None)
    assert reason == "round limit reached: 5 coaching rounds"
    rounds = read_rounds(made.rounds_path)
    assert [entry["scope"] for entry in rounds] == list(ROTATION)
    assert [entry["status"] for entry in rounds] == ["accepted", "rejected", "rejected", "accepted", "rejected"]
    # quote_first 2 -> 4, rewrite 4 -> 3 (regression), new wording 4 -> 4 (tie), second_try 4 -> 5,
    # a worked example 5 -> 5 (tie)
    assert [(e["validation_before"]["correct"], e["validation_after"]["correct"]) for e in rounds] == [
        (2, 4),
        (4, 3),
        (4, 4),
        (4, 5),
        (5, 5),
    ]
    assert playbooks.versions(made.playbook_dir) == ["v000", "v001", "v002"]
    final = playbooks.latest(made.playbook_dir)
    assert final.quote_first and final.second_try.enabled and not final.rewrite.enabled and not final.examples
    assert final.answer_instructions == ""  # the wording round was a tie and was not kept
    assert final.parent == "v001" and rounds[3]["version"] == "v002" and rounds[3]["from_version"] == "v001"
    assert sorted(p.name for p in made.rejected_dir.iterdir()) == ["round02.yaml", "round03.yaml", "round05.yaml"]
    first = rounds[0]
    assert first["kind"] == "coach" and first["edit_summary"] == [
        "quote_first on (tie the citation to the copied sentence)"
    ]
    assert first["paired"]["only_after_correct"] == 2 and first["teacher_cost_usd"] > 0
    assert first["batch"]["questions"] == 6 and first["validation_before"]["questions"] == 7
    assert first["validation_before"]["practice"] == {"correct": 2, "questions": 7}
    assert first["validation_before"]["dev"] == {"correct": 0, "questions": 0}
    assert rounds[2]["edits_dropped"] == ["wording for rewrite: outside this round's scope (answer)"]
    assert rounds[1]["batch"]["failures_shown"]  # ids of teach questions only
    assert all(
        shown.startswith("pr-pp-000") and int(shown[-1]) < 4 for e in rounds for shown in e["batch"]["failures_shown"]
    )
    assert len(Ledger(tmp_path / "ledger.jsonl").entries()) == 5


def test_the_dev_split_can_be_part_of_the_gate(tmp_path: Path) -> None:
    made = harness(tmp_path)
    dev = [
        Question(
            f"pp-90{n}", "paraphrase", None, "doc", "dev", f"DEVWORD question {n}?", (QUOTE.format(n=n),), ("24",), None
        )
        for n in range(3)
    ]
    config = LoopConfig(max_rounds=1, batch_size=6)
    run_rounds(made, FakeStudent(), items(), word_tokens, config, say=lambda _: None, extra_validation=dev)
    [entry] = read_rounds(made.rounds_path)
    assert entry["validation_before"]["questions"] == 10
    assert (
        entry["validation_before"]["practice"]["questions"] == 7 and entry["validation_before"]["dev"]["questions"] == 3
    )
    request = made.teacher.teacher.requests[0]  # type: ignore[attr-defined]
    assert "DEVWORD" not in request.user and "HELDOUTWORD" not in request.user and "TEACHWORD" in request.user


def test_the_teacher_never_sees_a_validation_question(tmp_path: Path) -> None:
    made = harness(tmp_path)
    run_rounds(made, FakeStudent(), items(), word_tokens, LoopConfig(max_rounds=4, batch_size=6), say=lambda _: None)
    requests = made.teacher.teacher.requests  # type: ignore[attr-defined]
    assert len(requests) == 4
    for request in requests:
        assert request.purpose == "coach"
        assert "TEACHWORD" in request.user  # failures of the teach split are shown
        assert "HELDOUTWORD" not in request.user and "HELDOUTWORD" not in request.system
        assert "CURRENT PLAYBOOK" in request.user and "VALIDATION" in request.user
    assert "THIS ROUND'S SCOPE: answer. You may change only the switches quote_first" in requests[0].user
    assert "EARLIER ROUNDS" in requests[1].user
    assert "- round 1 [scope: answer]: ACCEPTED as v001 (validation 2 -> 4)" in requests[1].user
    assert "- round 2 [scope: search]: REJECTED (validation 4 -> 3)" in requests[2].user
    assert "Correct by kind, before -> after: paraphrase 4 -> 3, unanswerable 0 -> 0." in requests[2].user
    assert "Failure types on validation with that candidate: fact right, citation does not cover" in requests[2].user


def test_edits_outside_the_scope_of_a_round_are_dropped() -> None:
    everything = PlaybookEdits.model_validate(
        {
            "diagnosis": "all at once",
            "switches": [
                {"name": "quote_first", "on": True, "reason": "r"},
                {"name": "rewrite", "on": True, "reason": "r"},
                {"name": "rerank_with_rewrite", "on": True, "reason": "r"},
            ],
            "instructions": [
                {"target": "answer", "text": "a", "reason": "r"},
                {"target": "verify", "text": "v", "reason": "r"},
                {"target": "rewrite", "text": "w", "reason": "r"},
            ],
            "examples_per_question": 2,
            "add_examples": [
                {"id": "e", "question": "q?", "excerpts": ["x"], "quotes": ["x"], "answer": "a [1]", "reason": "r"}
            ],
            "remove_examples": [{"key": "old", "reason": "r"}],
            "add_vocabulary": [{"user_says": "u", "guide_says": "g", "reason": "r"}],
            "remove_vocabulary": [{"key": "k", "reason": "r"}],
        }
    )
    answer, outside = restrict(everything, "answer")
    assert [s.name for s in answer.switches] == ["quote_first"]
    assert [i.target for i in answer.instructions] == ["answer", "verify"]
    assert answer.examples_per_question is None and not answer.add_examples and len(outside) == 8
    search, outside = restrict(everything, "search")
    assert [s.name for s in search.switches] == ["rewrite"]  # one search switch per round, the first one listed
    assert "switch rerank_with_rewrite: a search round changes one switch, the first one listed" in outside
    assert [i.target for i in search.instructions] == ["rewrite"] and search.add_vocabulary and search.remove_vocabulary
    examples, outside = restrict(everything, "worked examples")
    assert examples.examples_per_question == 2 and examples.add_examples and examples.remove_examples
    assert not examples.switches and not examples.instructions and not examples.add_vocabulary
    assert "switch quote_first: outside this round's scope (worked examples)" in outside
    assert [scope_of(n) for n in range(7)] == [*ROTATION, ROTATION[0], ROTATION[1]]
    assert set(ROTATION) == set(SCOPES)


def test_the_loop_stops_at_the_target_and_at_the_budget(tmp_path: Path) -> None:
    made = harness(tmp_path / "a")
    reason = run_rounds(
        made, FakeStudent(), items(), word_tokens, LoopConfig(max_rounds=9, target=0.5), say=lambda _: None
    )
    assert reason.startswith("target reached") and len(read_rounds(made.rounds_path)) == 1  # 4 of 7 after round 1

    poor = harness(tmp_path / "b", cap=0.001)
    reason = run_rounds(poor, FakeStudent(), items(), word_tokens, LoopConfig(max_rounds=9), say=lambda _: None)
    assert reason.startswith("budget:")
    assert read_rounds(poor.rounds_path) == [] and playbooks.versions(poor.playbook_dir) == ["v000"]


def test_the_loop_resumes_from_its_log(tmp_path: Path) -> None:
    made = harness(tmp_path)
    run_rounds(made, FakeStudent(), items(), word_tokens, LoopConfig(max_rounds=1), say=lambda _: None)
    again = Harness(made.teacher, True, made.results_dir, made.practice_path, made.playbook_dir)
    reason = run_rounds(again, FakeStudent(), items(), word_tokens, LoopConfig(max_rounds=1), say=lambda _: None)
    assert reason == "round limit reached: 1 coaching rounds"
    assert len(read_rounds(made.rounds_path)) == 1


def test_the_settings_round_passes_the_same_gate(tmp_path: Path) -> None:
    made = harness(tmp_path)
    base = playbooks.latest(made.playbook_dir)
    better = RetrievalSettings(**{**base.retrieval.__dict__, "final_k": 8})
    settings_round(made, FakeStudent(), items(), better, word_tokens, say=lambda _: None)
    settings_round(made, FakeStudent(), items(), better, word_tokens, say=lambda _: None)  # nothing new the second time
    rounds = read_rounds(made.rounds_path)
    assert [(e["kind"], e["status"]) for e in rounds] == [("settings", "accepted"), ("settings", "rejected")]
    assert playbooks.latest(made.playbook_dir).retrieval.final_k == 8
    assert json.loads(made.rounds_path.read_text().splitlines()[0])["teacher_cost_usd"] == 0.0


def test_failures_are_named_sampled_and_rendered() -> None:
    made = items()
    playbook = Playbook(version="v000")
    by_id = {item.id: item for item in made}
    wrong = ran(made[0].as_question(), playbook, False)
    right = ran(made[1].as_question(), playbook, True)
    answered = ran(made[10].as_question(), playbook, False)
    assert failure_type(right) is None
    assert failure_type(wrong) == "fact right, citation does not cover the evidence"
    assert failure_type(answered) == "unanswerable question answered"
    sample = sample_failures([wrong, right, answered, wrong, wrong], limit=2, seed=1)
    assert len(sample) == 2 and {failure_type(one) for one in sample} == {
        "fact right, citation does not cover the evidence",
        "unanswerable question answered",
    }
    text = render_failure(1, wrong, by_id[wrong.question.id])
    for expected in (
        "kind: paraphrase",
        "Question: How long may TEACHWORD number 0 run?",
        "[rewrite] job timeout default",
        'Gold evidence: "Each job of kind 0',
        "Evidence rank after reranking: 1",
        "Expected fact (patterns): 24",
        "[1] (contains the gold evidence) Jobs:",
        "Student's reply: Quote: x Answer: 24 hours [3]",
        "Final answer after code: 24 hours by default. [1]",
    ):
        assert expected in text
    assert "unanswerable (outside)" in render_failure(2, answered, by_id["pr-un-0010"])


def test_the_number_of_excerpts_is_checked_again_after_coaching(tmp_path: Path) -> None:
    made = harness(tmp_path)
    recheck_excerpts(made, FakeStudent(), items(), (5, 8, 10), word_tokens, say=lambda _: None)
    rounds = read_rounds(made.rounds_path)
    # K=5 is the current value and is skipped; K=8 helps this stand-in student and is kept; K=10 then does not.
    assert [(e["kind"], e["status"]) for e in rounds] == [("settings", "accepted"), ("settings", "rejected")]
    assert "K=8" in rounds[0]["proposed"] and "K=10" in rounds[1]["proposed"]
    assert playbooks.latest(made.playbook_dir).retrieval.final_k == 8


def test_a_note_about_the_harness_is_shown_to_the_teacher_and_is_not_a_round(tmp_path: Path) -> None:
    made = harness(tmp_path)
    config = LoopConfig(max_rounds=1, batch_size=6)
    run_rounds(made, FakeStudent(), items(), word_tokens, config, say=lambda _: None)
    append_note(made.rounds_path, "From round 2 on the lists\nare fused differently.")
    run_rounds(made, FakeStudent(), items(), word_tokens, LoopConfig(max_rounds=2, batch_size=6), say=lambda _: None)
    rounds = read_rounds(made.rounds_path)
    assert [entry["kind"] for entry in rounds] == ["coach", "note", "coach"]
    assert [entry.get("round") for entry in rounds] == [1, None, 2]
    assert rounds[2]["scope"] == ROTATION[1]
    request = made.teacher.teacher.requests[1]  # type: ignore[attr-defined]
    assert "- note from the harness: From round 2 on the lists are fused differently." in request.user
