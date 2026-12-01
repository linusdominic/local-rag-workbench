"""What code does with the student's replies: parsing, locating a quote, fusing lists, choosing excerpts."""

from __future__ import annotations

from ragbench.retrieval import Candidate
from ragbench.teach.playbook import Example, Playbook, Step, VocabularyNote
from ragbench.teach.student import (
    ATTRIBUTION_MARGIN,
    QUOTE_FORMAT,
    REWRITE_FORMAT,
    answer_reminder,
    answer_system,
    assign_citations,
    cite_by_scores,
    example_turns,
    fuse_lists,
    locate_quote,
    parse_decompose,
    parse_multi_query,
    parse_one_query,
    parse_quote_answer,
    split_sentences,
    step_system,
    weave,
)

EXCERPTS = [
    "Batch inference\nBatch jobs read their input from an Amazon S3 bucket. Results are written to another bucket.",
    "Timeouts\nEach job has a timeout, 24 hours by default and up to 168 hours, that you set with the "
    "timeoutDurationInHours field.",
    "Quotas\nThe number of records per job is limited. See the quotas page for the current values.",
]


def candidate(chunk_id: int, rank: int, score: float | None = None) -> Candidate:
    return Candidate(
        chunk_id=chunk_id,
        document_id="doc",
        strategy="section",
        ordinal=chunk_id,
        section_path="",
        page_start=1,
        page_end=1,
        char_start=chunk_id * 100,
        char_end=chunk_id * 100 + 99,
        header="",
        body=f"chunk {chunk_id}",
        tokens=10,
        dense_rank=rank,
        dense_score=0.5,
        keyword_rank=None,
        keyword_score=None,
        fused_rank=rank,
        fused_score=None,
        rerank_score=score,
    )


def test_parse_one_query() -> None:
    assert parse_one_query("batch inference job timeout") == "batch inference job timeout"
    assert parse_one_query('\nQuery: "batch inference job timeout"\nextra') == "batch inference job timeout"
    assert parse_one_query("Q1: batch timeout") == "batch timeout"
    assert parse_one_query("   \n") is None


def test_parse_multi_query() -> None:
    reply = (
        "Q1: batch job timeout\nQ2: timeoutDurationInHours default\nQ3: batch job timeout\nP: Each job has a timeout."
    )
    assert parse_multi_query(reply) == (
        ["batch job timeout", "timeoutDurationInHours default"],
        "Each job has a timeout.",
    )
    assert parse_multi_query("first query\n- second query\n3 third\nfourth") == (
        ["first query", "second query", "3 third"],
        None,
    )
    assert parse_multi_query("") == ([], None)


def test_parse_decompose() -> None:
    assert parse_decompose("ONE") is None
    assert parse_decompose("A: batch job timeout\nB: guardrail word filters") == (
        "batch job timeout",
        "guardrail word filters",
    )
    assert parse_decompose("A: same\nB: same") is None
    assert parse_decompose("A: only one part") is None


def test_parse_quote_answer() -> None:
    reply = 'Quote: "Each job has a timeout, 24 hours by default" [2]\nAnswer: 24 hours by default. [1]\nMore.'
    assert parse_quote_answer(reply) == (
        ["Each job has a timeout, 24 hours by default"],
        "24 hours by default. [1]\nMore.",
    )
    assert parse_quote_answer("Cita: una frase copiada\nRespuesta: Son 24 horas.") == (
        ["una frase copiada"],
        "Son 24 horas.",
    )
    assert parse_quote_answer("Quote 1: first one\nQuote 2: second one\nAnswer: both") == (
        ["first one", "second one"],
        "both",
    )
    assert parse_quote_answer("Just an answer. [3]") == ([], "Just an answer. [3]")


def test_a_quote_is_located_word_for_word_or_nearly() -> None:
    assert locate_quote("Each job has a timeout, 24 hours by default", EXCERPTS) == [2]
    assert locate_quote("each job has a TIMEOUT 24 hours   by default", EXCERPTS) == [2]  # case, spacing, punctuation
    # Not word for word: the student dropped two words. Most of its three-word runs are still in excerpt 2.
    assert locate_quote(
        "Each job has a timeout, 24 hours by default and up to 168 hours, set with the field", EXCERPTS
    ) == [2]
    assert locate_quote("Jobs can run as long as you like without any limit at all", EXCERPTS) == []
    assert locate_quote("timeout", EXCERPTS) == []  # too short to point anywhere
    assert locate_quote("See the quotas page", ["See the quotas page.", "Again: see the quotas page for values."]) == [
        1,
        2,
    ]


def test_the_citation_goes_to_the_excerpt_that_holds_the_quote() -> None:
    reply = "Quote: Each job has a timeout, 24 hours by default\nAnswer: The default is 24 hours [1]."
    assert assign_citations(reply, EXCERPTS) == (
        "The default is 24 hours. [2]",
        ["Each job has a timeout, 24 hours by default"],
    )
    two = (
        "Quote: Batch jobs read their input from an Amazon S3 bucket.\n"
        "Quote: The number of records per job is limited.\n"
        "Answer: Input comes from S3 and records are limited."
    )
    assert assign_citations(two, EXCERPTS)[0] == "Input comes from S3 and records are limited. [1][3]"
    # A quote that is nowhere: the model's own citation stays, and the checks will judge it.
    invented = "Quote: Jobs never expire under any circumstances at all.\nAnswer: They never expire. [3]"
    assert assign_citations(invented, EXCERPTS) == ("They never expire. [3]", [])
    assert assign_citations("Not in the documents.", EXCERPTS) == ("Not in the documents.", [])
    assert assign_citations("Quote: Each job has a timeout, 24 hours\nAnswer: Not in the documents.", EXCERPTS) == (
        "Not in the documents.",
        [],
    )
    assert assign_citations("The default is 24 hours. [2]", EXCERPTS) == ("The default is 24 hours. [2]", [])


def test_one_list_is_returned_as_it_is_and_further_lists_only_add() -> None:
    only = [candidate(1, 1), candidate(2, 2), candidate(3, 3)]
    assert fuse_lists([only], limit=2) == only[:2]
    first = [candidate(1, 1), candidate(2, 2), candidate(3, 3)]
    second = [candidate(3, 1), candidate(4, 2), candidate(5, 3), candidate(6, 4)]
    third = [candidate(7, 1), candidate(4, 2)]
    fused = fuse_lists([first, second, third], limit=3, extra_per_query=2)
    # The question's own candidates all stay, in their order. The second query adds 4 and 5 (two new ones,
    # 3 is already there, 6 is over its allowance), the third adds 7.
    assert [c.chunk_id for c in fused] == [1, 2, 3, 4, 5, 7]
    assert [c.fused_rank for c in fused] == [1, 2, 3, 4, 5, 6]
    assert {c.chunk_id for c in first} <= {c.chunk_id for c in fused}


def test_the_best_of_each_part_gets_a_place() -> None:
    main = [candidate(n, n) for n in (1, 2, 3, 4, 5, 6)]
    part_a = [candidate(7, 1), candidate(1, 2)]
    part_b = [candidate(8, 1), candidate(9, 2)]
    assert [c.chunk_id for c in weave(main, [part_a, part_b], 5)] == [7, 8, 1, 2, 9]
    assert [c.chunk_id for c in weave(main, [[], []], 3)] == [1, 2, 3]
    assert [c.chunk_id for c in weave([], [part_a], 5)] == [7, 1]


def test_the_playbook_words_the_steps_and_code_appends_the_format() -> None:
    notes = (VocabularyNote("bulk processing", "batch inference"),)
    plain = Playbook(version="v001")
    taught = Playbook(
        version="v002",
        rewrite=Step(True, "Name the feature the question is about."),
        vocabulary=notes,
        quote_first=True,
        answer_instructions="Answer only from the excerpts.",
    )
    system = step_system(taught, "rewrite")
    assert system.startswith("Name the feature the question is about.")
    assert "- bulk processing -> batch inference" in system and system.endswith(REWRITE_FORMAT)
    assert "Vocabulary" not in step_system(plain, "rewrite") and "Vocabulary" not in step_system(taught, "decompose")
    assert "P:" not in step_system(plain, "multi_query")
    assert "P:" in step_system(Playbook(version="v003", hypothetical_passage=True), "multi_query")
    assert answer_system(taught) == "Answer only from the excerpts.\n\n" + QUOTE_FORMAT
    assert answer_system(plain).startswith("You answer questions about AWS documentation")
    assert answer_reminder(plain).startswith("Write the answer and put the excerpt number")
    assert answer_reminder(taught) == "Write the Quote line, then the Answer line."


def test_a_worked_example_becomes_two_turns() -> None:
    example = Example(
        "e1",
        "How long?",
        ("Jobs read input.", "Each job has a timeout, 24 hours."),
        ("Each job has a timeout, 24 hours.",),
        "24 hours. [2]",
    )
    user, assistant = example_turns(Playbook(version="v001", quote_first=True), example)
    assert user["role"] == "user" and "[2] Each job has a timeout, 24 hours." in user["content"]
    assert user["content"].endswith("Write the Quote line, then the Answer line.")
    assert assistant == {
        "role": "assistant",
        "content": "Quote: Each job has a timeout, 24 hours.\nAnswer: 24 hours. [2]",
    }
    assert example_turns(Playbook(version="v001"), example)[1]["content"] == "24 hours. [2]"
    refusal = Example("e2", "Price?", ("Jobs read input.",), (), "Not in the documents.")
    assert example_turns(Playbook(version="v001", quote_first=True), refusal)[1]["content"] == "Not in the documents."


def test_an_answer_is_split_into_sentences_without_their_citations() -> None:
    answer = "The default is 24 hours [1]. It can be raised to 168 hours. [2][3]\n- Set timeoutDurationInHours. [9]"
    assert split_sentences(answer) == [
        "The default is 24 hours.",
        "It can be raised to 168 hours.",
        "- Set timeoutDurationInHours.",
    ]
    assert split_sentences("Use version 1.2 of the API, e.g. v1.2.3, for this.") == [
        "Use version 1.2 of the API, e.g. v1.2.3, for this."
    ]
    assert split_sentences("¿Cuánto dura? Dura 24 horas.") == ["¿Cuánto dura?", "Dura 24 horas."]
    assert split_sentences("[1] [2]") == []


def test_each_sentence_is_cited_to_its_best_excerpt_and_a_close_runner_up() -> None:
    sentences = ["The default is 24 hours.", "Input comes from a bucket.", "A third sentence."]
    scores = [
        [-3.0, 4.0, 1.0],  # excerpt 2 clearly: one citation
        [2.0, -5.0, 2.0 - ATTRIBUTION_MARGIN],  # excerpt 1, and excerpt 3 is exactly at the margin: both
    ]
    assert cite_by_scores(sentences, scores) == (
        "The default is 24 hours. [2] Input comes from a bucket. [1][3] A third sentence."
    )
    assert cite_by_scores(["Only one excerpt."], [[0.5]]) == "Only one excerpt. [1]"
    assert cite_by_scores(["A tie goes to the earlier excerpt."], [[1.0, 1.0, -9.0]]) == (
        "A tie goes to the earlier excerpt. [1][2]"
    )
