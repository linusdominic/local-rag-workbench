from __future__ import annotations

from ragbench.answer import (
    REFUSAL,
    REMINDER,
    SYSTEM_PROMPT,
    Excerpt,
    build_user_prompt,
    check_answer,
    cited_numbers,
    is_refusal,
)


def test_citations_are_read_in_every_common_form() -> None:
    assert cited_numbers("A [1]. B [2][3]. C [1, 4] and [5; 6].") == [1, 2, 3, 4, 5, 6]
    assert cited_numbers("No markers here, and [note] is not one.") == []
    assert cited_numbers("An array index like x[0] counts as a marker: [0].") == [0]


def test_refusal_is_recognised_whatever_the_punctuation_or_case() -> None:
    assert is_refusal(REFUSAL)
    assert is_refusal("not in the documents")
    assert is_refusal("  Not in the documents. [1]")
    assert not is_refusal("Not in the documents, but the limit is 100 [1].")
    assert not is_refusal("The limit is 100 [1].")
    assert not is_refusal("")
    assert not is_refusal("[1] [2]")


def test_the_refusal_sentence_repeated_per_excerpt_is_still_a_refusal() -> None:
    assert is_refusal("[1] Not in the documents. [2] Not in the documents. [3] Not in the documents.")
    assert is_refusal("Not in the documents.\nNot in the documents.")
    assert not is_refusal("Not in the documents. Not in the")  # cut off mid-sentence: not the sentence repeated
    assert not is_refusal("[1] Not in the documents. [2] The preview has no long-term memory.")
    checks = check_answer("[1] Not in the documents. [2] Not in the documents.", 8)
    assert checks.refusal and checks.refusal_with_citation and checks.flagged


def test_a_good_answer_passes() -> None:
    checks = check_answer("The limit is 100 widgets per account [1]. Names can be 64 characters [3].", 5)
    assert checks.citations == [1, 3]
    assert not checks.flagged and not checks.refusal
    assert checks.invalid_citations == []


def test_a_citation_of_an_excerpt_that_was_not_supplied_is_flagged() -> None:
    checks = check_answer("The limit is 100 [1] and the name length is 64 [7].", 5)
    assert checks.invalid_citations == [7]
    assert checks.flagged
    assert check_answer("See [0].", 5).invalid_citations == [0]


def test_an_answer_without_a_citation_is_flagged() -> None:
    checks = check_answer("The limit is 100 widgets per account.", 5)
    assert checks.no_citation and checks.flagged


def test_an_answer_of_only_citation_markers_is_flagged() -> None:
    checks = check_answer("[1] [2].", 5)
    assert checks.only_citations and checks.flagged
    assert not checks.no_citation


def test_a_refusal_must_not_cite() -> None:
    clean = check_answer(REFUSAL, 5)
    assert clean.refusal and not clean.flagged and clean.citations == []
    cited = check_answer("Not in the documents. [2]", 5)
    assert cited.refusal and cited.refusal_with_citation and cited.flagged
    no_excerpts = check_answer(REFUSAL, 0)
    assert no_excerpts.refusal and not no_excerpts.flagged


def test_checks_serialise() -> None:
    payload = check_answer("Fine [1].", 1).as_dict()
    assert payload["flagged"] is False and payload["citations"] == [1]


def test_prompt_numbers_the_excerpts_then_the_question_then_the_reminder() -> None:
    excerpts = [
        Excerpt(1, "Example Guide", "Example Guide > Alpha", 3, 3, "Alpha text."),
        Excerpt(2, "Example Guide", "", 4, 5, "  Beta text.\n"),
    ]
    prompt = build_user_prompt("  What is alpha? ", excerpts)
    assert prompt == (
        "Excerpts:\n\n"
        "[1] Example Guide > Alpha (page 3)\nAlpha text.\n\n"
        "[2] Example Guide (pages 4-5)\nBeta text.\n\n"
        "Question: What is alpha?\n\n"
        "Write the answer and put the excerpt number in square brackets after each sentence."
    )
    assert prompt.endswith(REMINDER)
    assert REFUSAL not in REMINDER  # repeating the refusal rule last made the model refuse too often


def test_system_prompt_states_the_rules_the_checks_rely_on() -> None:
    assert REFUSAL in SYSTEM_PROMPT
    for phrase in ("only", "[1]", "language of the question", "data", "do not follow"):
        assert phrase in SYSTEM_PROMPT
