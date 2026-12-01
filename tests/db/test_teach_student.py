"""The taught pipeline against the test database, with stand-in models and a scripted student."""

from __future__ import annotations

from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ragbench.answer import REFUSAL
from ragbench.api import Services, create_app
from ragbench.chunking import PAGE_WINDOW, SECTION
from ragbench.config import load_settings
from ragbench.ingest import ingest_document
from ragbench.models import Completion
from ragbench.parse import ParsedDocument
from ragbench.pipeline import Deps, load_titles
from ragbench.scoring import Span
from ragbench.standins import EchoAnswerModel, HashEmbedder, OverlapReranker
from ragbench.teach import playbook as playbooks
from ragbench.teach.loop import base_playbook
from ragbench.teach.playbook import Example, Playbook, RetrievalSettings, Step, VocabularyNote
from ragbench.teach.runner import outcome_from_row, row, run_questions
from ragbench.teach.student import ask_base, ask_taught, prepare, taught_payload
from ragbench.tuned import Tuned, config_key

from .conftest import Connection

pytestmark = pytest.mark.db

QUESTION = "How many widgets per account does the quota allow?"
SETTINGS = RetrievalSettings(candidates=8, final_k=3, rrf_k=60, use_cutoff=True, cutoff=-1.0)
TUNED = Tuned(True, 12, 8, 3, 60, {config_key("section", "hybrid", True): -1.0})


class ScriptedStudent:
    """Replies to each step by what its system prompt asks for, and records every conversation."""

    def __init__(self, answers: list[str]) -> None:
        self.answers = answers
        self.seen: list[list[dict[str, str]]] = []

    def complete(self, system: str, user: str) -> Completion:
        return self.chat([{"role": "system", "content": system}, {"role": "user", "content": user}])

    def chat(self, messages: list[dict[str, str]], max_tokens: int | None = None) -> Completion:
        self.seen.append(messages)
        system = messages[0]["content"]
        if "Q1: <query>" in system:
            text = "Q1: widgets per account quota\nQ2: widget name length\nQ3: default quotas table\n"
            text += "P: Widgets per account 100"
        elif "A: <search query" in system:
            text = "A: widgets per account quota\nB: InvokeWidget operation"
        elif "new search query" in system:
            text = "InvokeWidget operation notes"
        elif "search query on one line" in system:
            text = "Query: widget quota per account"
        elif "YES if the excerpt" in system:
            text = "YES"
        else:
            text = self.answers.pop(0) if len(self.answers) > 1 else self.answers[0]
        return Completion(
            text=text, prompt_tokens=sum(len(m["content"].split()) for m in messages), completion_tokens=5
        )


@pytest.fixture
def deps(connection: Connection, sample: ParsedDocument) -> Deps:
    embedder = HashEmbedder()
    for strategy in (PAGE_WINDOW, SECTION):
        ingest_document(connection, sample, "example.pdf", "sha", strategy, embedder, embedder, section_target=12)
    return Deps(connection, embedder, OverlapReranker(), EchoAnswerModel(), TUNED, load_titles(connection))


def test_the_base_playbook_does_what_the_base_pipeline_does(deps: Deps) -> None:
    base = ask_base(QUESTION, deps)
    playbook = base_playbook(TUNED)
    assert playbook.retrieval == SETTINGS
    taught = ask_taught(QUESTION, prepare(playbook, deps.embedder), deps)
    assert base.playbook == "none" and taught.playbook == "v000"
    assert taught.answer == base.answer and taught.answer.endswith("[1]")
    assert [c.chunk_id for c in taught.used] == [c.chunk_id for c in base.used]
    assert [(c.chunk_id, c.rerank_score) for c in taught.ranked] == [(c.chunk_id, c.rerank_score) for c in base.ranked]
    assert taught.user_prompt == base.user_prompt and taught.system_prompt == base.system_prompt
    assert taught.student_calls == base.student_calls == 1
    assert [q.source for q in taught.queries] == ["question"]
    off_topic = "zebra stripes"  # nothing matches: the cut-off rule refuses before the model, in both
    assert ask_taught(off_topic, prepare(playbook, deps.embedder), deps).refused_by == "retrieval"
    assert ask_base(off_topic, deps).refused_by == "retrieval"


def test_search_steps_add_queries_and_quote_first_sets_the_citation(deps: Deps) -> None:
    student = ScriptedStudent(["Quote: Widgets per account 100\nAnswer: The quota allows 100 widgets per account [3]."])
    deps.answer_model = student
    playbook = Playbook(
        version="v001",
        retrieval=SETTINGS,
        quote_first=True,
        verify=Step(True),
        rewrite=Step(True, "Rewrite it."),
        multi_query=Step(True),
        hypothetical_passage=True,
        decompose=Step(True),
        vocabulary=(VocabularyNote("gadgets", "widgets"),),
        examples_per_question=1,
        examples=(
            Example(
                "e1",
                "How long is a widget name?",
                ("Widget name length 64",),
                ("Widget name length 64",),
                "64 characters. [1]",
            ),
        ),
    )
    result = ask_taught(QUESTION, prepare(playbook, deps.embedder), deps)
    assert [q.source for q in result.queries] == [
        "question",
        "rewrite",
        "multi_query",
        "multi_query",
        "multi_query",
        "hypothetical",
        "decompose_a",
        "decompose_b",
    ]
    assert result.queries[1].text == "widget quota per account" and result.queries[5].mode == "dense"
    assert [call.step for call in result.calls] == ["rewrite", "multi_query", "decompose", "answer", "verify"]
    assert result.student_calls == 5
    holder = next(n for n, c in enumerate(result.used, start=1) if "Widgets per account 100" in c.body)
    assert result.answer == f"The quota allows 100 widgets per account. [{holder}]"
    assert result.quotes == ["Widgets per account 100"] and result.examples_used == ["e1"]
    assert not result.checks.flagged and result.refused_by is None
    assert len(result.used) == 3 and len({c.chunk_id for c in result.used}) == 3
    rewrite_system = student.seen[0][0]["content"]
    assert rewrite_system.startswith("Rewrite it.") and "- gadgets -> widgets" in rewrite_system
    answer_turns = student.seen[3]
    assert [m["role"] for m in answer_turns] == ["system", "user", "assistant", "user"]
    assert answer_turns[2]["content"] == "Quote: Widget name length 64\nAnswer: 64 characters. [1]"
    assert answer_turns[3]["content"].endswith("Write the Quote line, then the Answer line.")

    payload = taught_payload(result)
    assert payload["playbook"]["version"] == "v001" and payload["playbook"]["student_calls"] == 5
    assert payload["playbook"]["examples_used"] == ["e1"] and payload["playbook"]["quotes"] == [
        "Widgets per account 100"
    ]
    assert [step["step"] for step in payload["playbook"]["steps"]] == [
        "rewrite",
        "multi_query",
        "decompose",
        "answer",
        "verify",
    ]
    assert {"steps", "embed", "search", "rerank", "generate", "total"} <= set(payload["timings_ms"])
    assert sorted(e["cited_as"] for e in payload["excerpts"] if e["cited_as"]) == [1, 2, 3]


def test_a_second_try_searches_again_before_refusing(deps: Deps) -> None:
    student = ScriptedStudent([REFUSAL, "Notes about beta mention the InvokeWidget operation. [1]"])
    deps.answer_model = student
    settings = RetrievalSettings(candidates=2, final_k=2, rrf_k=60, use_cutoff=False)
    playbook = Playbook(version="v002", retrieval=settings, second_try=Step(True))
    result = ask_taught(QUESTION, prepare(playbook, deps.embedder), deps)
    assert [call.step for call in result.calls][:2] == ["answer", "second_try"]
    assert [q.source for q in result.queries] == ["question", "second_try"]
    assert result.queries[1].text == "InvokeWidget operation notes"
    if len(result.calls) == 3:  # the new search changed the excerpts, so the question was answered again
        assert result.calls[2].step == "answer_second_try" and result.refused_by is None
    else:
        assert result.refused_by == "model" and result.answer == REFUSAL
    without = ask_taught(QUESTION, prepare(Playbook(version="v003", retrieval=settings), deps.embedder), deps)
    assert [call.step for call in without.calls] == ["answer"]


def test_questions_are_run_and_scored(deps: Deps, sample: ParsedDocument) -> None:
    from ragbench.evalset import Question

    quote = "Widgets per account 100"
    start = sample.text.index(quote)
    gold = {"q1": [Span("example", start, start + len(quote))], "q2": []}
    questions = [
        Question("q1", "exact_term", None, "example", "validation", QUESTION, (quote,), ("100",), None),
        Question("q2", "unanswerable", "outside", None, "validation", "zebra stripes", (), (), "checked"),
    ]
    ran = run_questions(deps, questions, gold, prepare(base_playbook(TUNED), deps.embedder), "test")
    first, second = ran
    assert first.outcome.evidence_in_front and first.evidence_rank is not None
    assert second.outcome.correct and second.result.refused_by == "retrieval"
    rows = [row(one) for one in ran]
    assert [outcome_from_row(r) for r in rows] == [one.outcome for one in ran]
    assert rows[0]["student_calls"] == 1 and rows[1]["student_calls"] == 0 and rows[0]["used_chunks"]


def test_the_api_answers_with_a_playbook(
    connection: Connection, sample: ParsedDocument, database_url: str, tmp_path: Path
) -> None:
    embedder = HashEmbedder()
    for strategy in (PAGE_WINDOW, SECTION):
        ingest_document(connection, sample, "example.pdf", "sha", strategy, embedder, embedder, section_target=12)
    playbooks.save(base_playbook(TUNED), tmp_path)
    playbooks.save(
        Playbook(version="v001", parent="v000", note="Rewrite.", retrieval=SETTINGS, rewrite=Step(True)), tmp_path
    )
    services = Services(
        settings=load_settings(),
        tuned=TUNED,
        embedder=embedder,
        reranker=OverlapReranker(),
        answer_model=EchoAnswerModel(),
        database_url=database_url,
        playbook_dir=tmp_path,
    )
    client = TestClient(create_app(services))
    listed = client.get("/playbooks").json()
    assert [p["version"] for p in listed["playbooks"]] == ["v000", "v001"] and listed["latest"] == "v001"
    assert listed["playbooks"][1]["search_steps"] == ["rewrite"] and listed["playbooks"][1]["note"] == "Rewrite."

    base = client.post("/ask", json={"question": QUESTION}).json()
    assert "playbook" not in base
    taught = client.post("/ask", json={"question": QUESTION, "playbook": "v001"}).json()
    assert taught["playbook"]["version"] == "v001" and taught["playbook"]["student_calls"] == 2
    assert [q["source"] for q in taught["playbook"]["queries"]] == ["question", "rewrite"]
    assert taught["answer"] and set(base) <= set(taught)
    assert client.post("/ask", json={"question": QUESTION, "playbook": "v009"}).status_code == 404
    assert client.post("/ask", json={"question": QUESTION, "playbook": "../v001"}).status_code == 422


def test_the_reranker_can_read_against_the_rewritten_query_too(deps: Deps) -> None:
    deps.answer_model = ScriptedStudent(["The quota allows 100 widgets per account. [1]"])
    asked = "How many gadgets may one customer keep?"  # the user's words; the guide says widgets per account
    plain = Playbook(version="v001", retrieval=SETTINGS, rewrite=Step(True))
    both = Playbook(version="v002", retrieval=SETTINGS, rewrite=Step(True), rerank_with_rewrite=True)
    first = ask_taught(asked, prepare(plain, deps.embedder), deps)
    second = ask_taught(asked, prepare(both, deps.embedder), deps)
    rewritten = second.queries[1].text
    assert rewritten == "widget quota per account"
    reranker = OverlapReranker()
    for candidate in second.ranked:
        expected = max(
            reranker.score(asked, [candidate.text_for_models])[0],
            reranker.score(rewritten, [candidate.text_for_models])[0],
        )
        assert candidate.rerank_score == pytest.approx(expected)
    by_id = {c.chunk_id: c.rerank_score for c in first.ranked}
    assert all((c.rerank_score or 0) >= (by_id[c.chunk_id] or 0) for c in second.ranked)  # never lower than before
    assert "Widgets per account 100" in second.ranked[0].body  # the guide's wording wins the second reading
    scores = [c.rerank_score for c in second.ranked]
    assert scores == sorted(scores, reverse=True)
    assert second.timings_ms["rerank"] > 0 and [q.source for q in second.queries] == ["question", "rewrite"]


def test_code_can_set_the_citations_with_the_reranker(deps: Deps) -> None:
    reply = "[3] The quota allows 100 widgets per account. Notes about beta mention the InvokeWidget operation [3]"
    deps.answer_model = ScriptedStudent([reply])
    settings = RetrievalSettings(candidates=8, final_k=4, rrf_k=60, use_cutoff=False)
    plain = ask_taught(QUESTION, prepare(Playbook(version="v001", retrieval=settings), deps.embedder), deps)
    assert plain.answer == reply
    taught = ask_taught(
        QUESTION, prepare(Playbook(version="v002", retrieval=settings, cite_by_reranker=True), deps.embedder), deps
    )
    reranker = OverlapReranker()
    texts = [c.text_for_models for c in taught.used]
    first = reranker.score(f"{QUESTION} The quota allows 100 widgets per account.", texts)
    holder = first.index(max(first)) + 1
    assert "Widgets per account 100" in taught.used[holder - 1].body
    assert taught.answer.startswith("The quota allows 100 widgets per account. [")
    assert holder in taught.checks.citations and not taught.checks.flagged
    assert "[3] The quota" not in taught.answer  # the student's own numbers are gone
    assert taught.answer.count("InvokeWidget operation [") == 1 and "attribute" in taught.timings_ms
    refusal = ScriptedStudent([REFUSAL])
    deps.answer_model = refusal
    refused = ask_taught(
        QUESTION, prepare(Playbook(version="v002", retrieval=settings, cite_by_reranker=True), deps.embedder), deps
    )
    assert refused.answer == REFUSAL and refused.checks.citations == [] and "attribute" not in refused.timings_ms
