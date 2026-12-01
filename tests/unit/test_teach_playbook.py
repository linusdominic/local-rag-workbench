"""The playbook: its file form, its length bounds, the teacher's edits and the choice of worked examples."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import pytest

from ragbench.teach import playbook as playbooks
from ragbench.teach.playbook import (
    ANSWER_INSTRUCTION_TOKENS,
    EXAMPLE_TOKENS,
    STEP_INSTRUCTION_TOKENS,
    VOCABULARY_NOTES,
    Example,
    Playbook,
    PlaybookError,
    RetrievalSettings,
    Step,
    VocabularyNote,
    apply_edits,
    example_problem,
    select_examples,
    word_tokens,
)
from ragbench.teach.schemas import PlaybookEdits

EXAMPLE = Example(
    id="v001-timeout",
    question="How long can a batch job run by default?",
    excerpts=("Batch jobs read their input from a bucket.", "Each job has a timeout, 24 hours by default."),
    quotes=("Each job has a timeout, 24 hours by default.",),
    answer="A job runs for at most 24 hours by default. [2]",
)
FULL = Playbook(
    version="v003",
    parent="v002",
    note="A note.",
    retrieval=RetrievalSettings(
        chunking="page_window", search="dense", exact=True, candidates=100, final_k=8, cutoff=-4.5
    ),
    answer_instructions="Answer from the excerpts.\nCite them.",
    answer_reminder="Write the Quote line, then the Answer line.",
    quote_first=True,
    cite_by_reranker=True,
    verify=Step(True, "Check it."),
    examples_per_question=2,
    rewrite=Step(True, "Rewrite the question.\nUse the guides' words."),
    rerank_with_rewrite=True,
    multi_query=Step(True, ""),
    hypothetical_passage=True,
    decompose=Step(False, "Split it."),
    second_try=Step(True, "Try again."),
    vocabulary=(VocabularyNote("bulk processing", "batch inference"),),
    examples=(EXAMPLE,),
)


def edits(**changes: object) -> PlaybookEdits:
    base: dict[str, object] = {
        "diagnosis": "what this round changes",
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


def test_a_playbook_round_trips_through_its_file(tmp_path: Path) -> None:
    path = playbooks.save(FULL, tmp_path)
    assert path.name == "v003.yaml"
    assert playbooks.load("v003", tmp_path, word_tokens) == FULL
    text = path.read_text()
    assert "instructions: |" in text  # multi-line wording is a block, so a diff shows changed lines
    playbooks.save(Playbook(version="v000"), tmp_path)
    assert playbooks.versions(tmp_path) == ["v000", "v003"]
    assert playbooks.latest(tmp_path) == FULL
    assert playbooks.next_version(tmp_path) == "v004"
    assert playbooks.next_version(tmp_path / "empty") == "v000"
    for bad in ("../v003", "v3", "latest"):
        with pytest.raises(PlaybookError):
            playbooks.load(bad, tmp_path)


def test_the_base_playbook_teaches_nothing() -> None:
    base = Playbook(version="v000")
    assert not base.teaches_answer and base.search_steps_on == []
    assert FULL.teaches_answer and FULL.search_steps_on == [
        "rewrite",
        "rerank_with_rewrite",
        "multi_query",
        "second_try",
    ]


def test_the_length_bounds_are_enforced() -> None:
    long_answer = " ".join(["word"] * 301)  # 402 tokens by the test counter
    assert word_tokens(long_answer) > ANSWER_INSTRUCTION_TOKENS
    with pytest.raises(PlaybookError, match="answer instructions"):
        playbooks.validate(replace(FULL, answer_instructions=long_answer), word_tokens)
    playbooks.validate(replace(FULL, answer_instructions=" ".join(["word"] * 300)), word_tokens)
    long_step = " ".join(["word"] * 151)
    assert word_tokens(long_step) > STEP_INSTRUCTION_TOKENS
    with pytest.raises(PlaybookError, match="instructions of rewrite"):
        playbooks.validate(replace(FULL, rewrite=Step(True, long_step)), word_tokens)
    with pytest.raises(PlaybookError, match="reminder"):
        playbooks.validate(replace(FULL, answer_reminder=" ".join(["word"] * 60)), word_tokens)
    many = tuple(VocabularyNote(f"term {n}", f"guide term {n}") for n in range(VOCABULARY_NOTES + 1))
    with pytest.raises(PlaybookError, match="vocabulary"):
        playbooks.validate(replace(FULL, vocabulary=many), word_tokens)
    with pytest.raises(PlaybookError, match="examples per question"):
        playbooks.validate(replace(FULL, examples_per_question=4), word_tokens)
    with pytest.raises(PlaybookError, match="K <= N"):
        playbooks.validate(replace(FULL, retrieval=RetrievalSettings(candidates=5, final_k=8)), word_tokens)
    # Without a counter only the structure is checked: the API loads a playbook that way.
    playbooks.validate(replace(FULL, answer_instructions=long_answer), None)


def test_a_worked_example_has_to_hold_together() -> None:
    assert example_problem(EXAMPLE, word_tokens) is None
    assert example_problem(replace(EXAMPLE, answer="24 hours. [1]"), word_tokens) == (
        "the answer does not cite the excerpt its quote comes from"
    )
    assert example_problem(replace(EXAMPLE, quotes=("Each job has a timeout of 24 hours.",)), word_tokens) == (
        "a quote is not found word for word in the example's excerpts"
    )
    assert example_problem(replace(EXAMPLE, answer="24 hours."), word_tokens) is not None
    assert example_problem(replace(EXAMPLE, answer="24 hours. [3]"), word_tokens) is not None
    assert (
        example_problem(replace(EXAMPLE, quotes=()), word_tokens) == "an answer example needs the sentence it rests on"
    )
    refusal = replace(EXAMPLE, quotes=(), answer="Not in the documents.")
    assert example_problem(refusal, word_tokens) is None
    assert example_problem(replace(refusal, quotes=EXAMPLE.quotes), word_tokens) is not None
    padded = replace(EXAMPLE, excerpts=(*EXAMPLE.excerpts, " ".join(["word"] * 240)))
    assert example_problem(padded, word_tokens) == f"longer than {EXAMPLE_TOKENS} tokens"


def test_edits_are_applied_and_the_ones_that_break_a_rule_are_dropped() -> None:
    base = Playbook(
        version="v001", vocabulary=(VocabularyNote("bulk processing", "batch inference"),), examples=(EXAMPLE,)
    )
    proposal = edits(
        switches=[
            {"name": "quote_first", "on": True, "reason": "r"},
            {"name": "rewrite", "on": True, "reason": "r"},
            {"name": "hypothetical_passage", "on": True, "reason": "r"},
            {"name": "rerank_with_rewrite", "on": True, "reason": "r"},
        ],
        instructions=[
            {"target": "answer", "text": "Use only the excerpts.", "reason": "r"},
            {"target": "rewrite", "text": "Name the feature.", "reason": "r"},
            {"target": "second_try", "text": " ".join(["word"] * 200), "reason": "too long"},
            {"target": "answer_reminder", "text": "Two\nlines.", "reason": "not one line"},
        ],
        examples_per_question=2,
        add_examples=[
            {
                "id": "Spanish One!",
                "question": "¿Cuánto dura un trabajo?",
                "excerpts": ["Each job has a timeout, 24 hours by default."],
                "quotes": ["Each job has a timeout, 24 hours by default."],
                "answer": "Dura 24 horas por defecto. [1]",
                "reason": "r",
            },
            {
                "id": "broken",
                "question": "Q?",
                "excerpts": ["Some text."],
                "quotes": ["Other text entirely."],
                "answer": "A. [1]",
                "reason": "r",
            },
        ],
        remove_examples=[{"key": "v001-timeout", "reason": "r"}, {"key": "nope", "reason": "r"}],
        add_vocabulary=[
            {"user_says": "guard", "guide_says": "guardrail", "reason": "r"},
            {"user_says": "bulk processing", "guide_says": "batch", "reason": "duplicate"},
        ],
        remove_vocabulary=[{"key": "missing", "reason": "r"}],
    )
    candidate, dropped = apply_edits(base, proposal, "v002", word_tokens)
    assert candidate.version == "v002" and candidate.parent == "v001" and candidate.note == "what this round changes"
    assert candidate.quote_first and candidate.hypothetical_passage and candidate.rerank_with_rewrite
    assert candidate.rewrite == Step(True, "Name the feature.")
    assert candidate.answer_instructions == "Use only the excerpts."
    assert candidate.second_try == Step() and candidate.answer_reminder == ""
    assert candidate.examples_per_question == 2
    assert [example.id for example in candidate.examples] == ["v002-spanish-one"]
    assert [note.user_says for note in candidate.vocabulary] == ["bulk processing", "guard"]
    assert len(dropped) == 6
    assert any("second_try" in line and "bound" in line for line in dropped)
    assert base.examples == (EXAMPLE,)  # the playbook that was edited is unchanged


def test_switching_a_step_off_keeps_its_wording() -> None:
    proposal = edits(
        switches=[{"name": "rewrite", "on": False, "reason": "r"}, {"name": "verify", "on": False, "reason": "r"}]
    )
    candidate, dropped = apply_edits(FULL, proposal, "v004", word_tokens)
    assert dropped == []
    assert candidate.rewrite == Step(False, FULL.rewrite.instructions)
    assert candidate.verify == Step(False, "Check it.")


def test_the_examples_nearest_to_the_question_are_chosen() -> None:
    bank = [replace(EXAMPLE, id=name) for name in ("a", "b", "c", "d")]
    vectors = [[1.0, 0.0], [0.6, 0.8], [0.0, 1.0], [0.6, 0.8]]
    question = [0.8, 0.6]
    # cosines: a 0.80, b 0.96, c 0.60, d 0.96. The most similar is shown last; a tie keeps the bank's order.
    assert [e.id for e in select_examples(bank, vectors, question, 1)] == ["b"]
    assert [e.id for e in select_examples(bank, vectors, question, 2)] == ["d", "b"]
    assert [e.id for e in select_examples(bank, vectors, question, 3)] == ["a", "d", "b"]
    assert [e.id for e in select_examples(bank, vectors, question, 9)] == ["c", "a", "d", "b"]
    assert select_examples(bank, vectors, question, 0) == []
    assert select_examples([], [], question, 2) == []
    with pytest.raises(ValueError, match="one vector per example"):
        select_examples(bank, vectors[:2], question, 1)
