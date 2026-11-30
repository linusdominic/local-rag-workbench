"""The whole path with stand-in models: ingest, retrieve, rerank, abstain, answer, check."""

from __future__ import annotations

from dataclasses import replace

import pytest

from ragbench.answer import REFUSAL
from ragbench.chunking import PAGE_WINDOW, SECTION
from ragbench.ingest import ingest_document
from ragbench.parse import ParsedDocument
from ragbench.pipeline import Deps, RetrievalConfig, answer, ask, load_titles, result_payload, retrieve
from ragbench.standins import EchoAnswerModel, HashEmbedder, OverlapReranker
from ragbench.tuned import Tuned, config_key

from .conftest import Connection

pytestmark = pytest.mark.db

QUESTION = "How many widgets per account does the quota allow?"


@pytest.fixture
def deps(connection: Connection, sample: ParsedDocument) -> Deps:
    embedder = HashEmbedder()
    for strategy in (PAGE_WINDOW, SECTION):
        ingest_document(connection, sample, "example.pdf", "sha", strategy, embedder, embedder, section_target=12)
    tuned = Tuned(
        tuned=True,
        section_target_tokens=12,
        candidates=8,
        final_k=3,
        rrf_k=60,
        cutoffs={config_key("section", "hybrid", True): -1.0, config_key("section", "dense", False): 0.2},
    )
    return Deps(
        connection=connection,
        embedder=embedder,
        reranker=OverlapReranker(),
        answer_model=EchoAnswerModel(),
        tuned=tuned,
        titles=load_titles(connection),
    )


def test_ask_answers_with_a_citation_and_shows_its_work(deps: Deps) -> None:
    config = RetrievalConfig(candidates=8, final_k=3)
    result = ask(QUESTION, config, deps)
    assert result.refused_by is None
    assert result.answer.endswith("[1]") and not result.checks.flagged
    assert "Widgets per account 100" in result.used[0].body
    assert [c.rerank_rank for c in result.trace.ranked] == list(range(1, len(result.trace.ranked) + 1))
    scores = [c.rerank_score for c in result.trace.ranked]
    assert scores == sorted(scores, reverse=True)

    payload = result_payload(result)
    assert set(payload) == {
        "question", "answer", "refused_by", "abstention", "checks", "config",
        "excerpts", "timings_ms", "sql", "prompt", "usage",
    }  # fmt: skip
    assert set(payload["timings_ms"]) == {"embed", "search", "rerank", "generate", "total"}
    assert payload["sql"]["statement"].startswith("WITH dense AS")
    assert payload["prompt"]["user"].endswith(f"Question: {QUESTION}")
    assert "[1] Example Guide > Alpha > Alpha details (page 3)" in payload["prompt"]["user"]
    assert [e["cited_as"] for e in payload["excerpts"][:3]] == [1, 2, 3]
    first = payload["excerpts"][0]
    for key in (
        "dense_rank",
        "dense_score",
        "keyword_rank",
        "keyword_score",
        "fused_rank",
        "fused_score",
        "rerank_score",
    ):
        assert key in first
    assert payload["abstention"] == {"abstain": False, "signal": "rerank", "score": scores[0], "cutoff": -1.0}


def test_every_stage_can_be_switched(deps: Deps) -> None:
    for chunking in ("section", "page_window"):
        for search in ("dense", "keyword", "hybrid"):
            for rerank in (False, True):
                config = RetrievalConfig(chunking=chunking, search=search, rerank=rerank, candidates=8, final_k=3)
                trace = retrieve(QUESTION, config, deps)
                assert trace.ranked, (chunking, search, rerank)
                assert {c.strategy for c in trace.ranked} == {chunking}
                assert ("embed" in trace.timings_ms) == (search != "keyword")
                assert ("rerank" in trace.timings_ms) == rerank
                assert all((c.rerank_score is not None) == rerank for c in trace.ranked)
                if not rerank:
                    assert [c.fused_rank for c in trace.ranked] == list(range(1, len(trace.ranked) + 1))


def test_retrieval_is_repeatable(deps: Deps) -> None:
    config = RetrievalConfig(candidates=8, final_k=3)
    first = retrieve(QUESTION, config, deps)
    second = retrieve(QUESTION, config, deps)
    assert [(c.chunk_id, c.rerank_score, c.fused_score) for c in first.ranked] == [
        (c.chunk_id, c.rerank_score, c.fused_score) for c in second.ranked
    ]


def test_a_question_below_the_cutoff_is_refused_before_the_model_is_called(deps: Deps) -> None:
    class Unreachable(EchoAnswerModel):
        def complete(self, system: str, user: str):  # type: ignore[no-untyped-def]
            raise AssertionError("the answer model must not be called")

    deps.answer_model = Unreachable()
    config = RetrievalConfig(search="dense", rerank=False, candidates=8, final_k=3)
    result = ask("zebra giraffe hippopotamus", config, deps)  # shares no word with the corpus: cosine 0
    assert result.refused_by == "retrieval"
    assert result.answer == REFUSAL and result.used == [] and result.user_prompt is None
    assert result.trace.decision is not None and result.trace.decision.abstain
    assert result.trace.decision.signal == "dense"
    assert "generate" not in result.timings_ms
    assert not result.checks.flagged  # a refusal without a citation is a clean answer
    payload = result_payload(result)
    assert payload["prompt"] is None and payload["refused_by"] == "retrieval"


def test_the_model_layer_can_be_measured_on_its_own(deps: Deps) -> None:
    config = RetrievalConfig(search="dense", rerank=False, candidates=8, final_k=3)
    trace = retrieve("zebra giraffe hippopotamus", config, deps)
    forced = answer(trace, deps, force_model=True)
    assert forced.refused_by is None and forced.user_prompt is not None  # the echo model always answers
    off = ask("zebra giraffe hippopotamus", replace(config, abstain=False), deps)
    assert off.trace.decision is None and off.refused_by is None


def test_no_cutoff_for_a_configuration_means_no_rule(deps: Deps) -> None:
    config = RetrievalConfig(search="keyword", rerank=False, candidates=8, final_k=3)
    assert retrieve(QUESTION, config, deps).decision is None


def test_nothing_retrieved_is_a_refusal(deps: Deps) -> None:
    config = RetrievalConfig(search="keyword", rerank=False, candidates=8, final_k=3)
    result = ask("zebra", config, deps)
    assert result.trace.ranked == [] and result.refused_by == "retrieval" and result.answer == REFUSAL


def test_document_filter_and_validation(deps: Deps) -> None:
    config = RetrievalConfig(candidates=8, final_k=3, document="example")
    assert retrieve(QUESTION, config, deps).ranked
    assert retrieve(QUESTION, replace(config, document="other"), deps).ranked == []
    with pytest.raises(ValueError, match="final_k"):
        retrieve(QUESTION, RetrievalConfig(candidates=3, final_k=5), deps)
    with pytest.raises(ValueError, match="search"):
        retrieve(QUESTION, RetrievalConfig(search="fuzzy"), deps)
