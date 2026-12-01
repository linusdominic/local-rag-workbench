"""Run a list of questions through the student and score every answer.

The same function runs practice questions for the coaching loop and the test split for
the report. It does not know which it is given.
"""

from __future__ import annotations

import time
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ragbench.config import Settings
from ragbench.db import connect
from ragbench.evalset import Question, contains_expected_fact
from ragbench.models import LlamaAnswerModel, LlamaEmbedder, LlamaReranker
from ragbench.pipeline import Deps, load_titles
from ragbench.scoring import Span, first_full_rank
from ragbench.teach.cache import CachedAnswerModel, CachedEmbedder, CachedReranker, DiskCache
from ragbench.teach.score import Outcome, evidence_covered
from ragbench.teach.student import Prepared, TaughtResult, ask_base, ask_taught
from ragbench.tuned import load_tuned

CACHE_FILE = "teach-cache.sqlite"


@contextmanager
def open_deps(settings: Settings, use_cache: bool) -> Iterator[Deps]:
    """The real database and model servers. With use_cache, repeated model calls are read from .run/."""
    embedder: Any = LlamaEmbedder(settings.embed_url)
    reranker: Any = LlamaReranker(settings.rerank_url)
    answer_model: Any = LlamaAnswerModel(settings.chat_url)
    cache: DiskCache | None = None
    if use_cache:
        cache = DiskCache(settings.run_dir / CACHE_FILE)
        embedder = CachedEmbedder(embedder, cache)
        reranker = CachedReranker(reranker, cache)
        answer_model = CachedAnswerModel(answer_model, cache)
    try:
        with connect(settings.database_url) as connection:
            deps = Deps(
                connection=connection,
                embedder=embedder,
                reranker=reranker,
                answer_model=answer_model,
                tuned=load_tuned(),
                titles=load_titles(connection),
            )
            if not deps.titles:
                raise SystemExit("the database has no documents. Run `make ingest` first.")
            yield deps
    finally:
        if cache is not None:
            cache.close()


@dataclass
class Ran:
    question: Question
    result: TaughtResult
    outcome: Outcome
    evidence_rank: int | None  # rank of the evidence among the reranked candidates, None when it is not there


def score_result(question: Question, gold: Sequence[Span], result: TaughtResult) -> Outcome:
    refused = result.refused_by is not None
    used = [Span(c.document_id, c.char_start, c.char_end) for c in result.used]
    cited = [used[n - 1] for n in result.checks.citations if 1 <= n <= len(used)]
    if question.answerable:
        # What retrieval put in front of the student. When the rule refused, nothing was shown;
        # the excerpts that would have been shown are the top K of the ranking.
        shown = used or [Span(c.document_id, c.char_start, c.char_end) for c in result.ranked[: result.config.final_k]]
        in_front = evidence_covered(shown, gold, question.needs_all_evidence)
        covering = evidence_covered(cited, gold, question.needs_all_evidence)
        fact = contains_expected_fact(result.answer, question.must_include)
    else:
        in_front = covering = fact = False
    return Outcome(
        id=question.id,
        kind=question.kind,
        answerable=question.answerable,
        refused=refused,
        contains_fact=fact,
        cited_covering=covering,
        flagged=result.checks.flagged,
        evidence_in_front=in_front,
    )


def run_one(deps: Deps, question: Question, gold: Sequence[Span], prepared: Prepared | None) -> Ran:
    result = ask_base(question.question, deps) if prepared is None else ask_taught(question.question, prepared, deps)
    rank: int | None = None
    if question.answerable:
        ranked = [Span(c.document_id, c.char_start, c.char_end) for c in result.ranked]
        rank = first_full_rank(ranked, gold, need_all=question.needs_all_evidence)
    return Ran(question=question, result=result, outcome=score_result(question, gold, result), evidence_rank=rank)


def run_questions(
    deps: Deps,
    questions: Sequence[Question],
    gold: dict[str, list[Span]],
    prepared: Prepared | None,
    label: str,
    log: Path | None = None,
) -> list[Ran]:
    ran: list[Ran] = []
    started = time.perf_counter()
    correct = 0
    for position, question in enumerate(questions, start=1):
        one = run_one(deps, question, gold.get(question.id, []), prepared)
        ran.append(one)
        correct += one.outcome.correct
        if position % 10 == 0 or position == len(questions):
            line = (
                f"{label}: {position}/{len(questions)} questions, {correct} correct, "
                f"{time.perf_counter() - started:.0f} s"
            )
            print(line)
            if log is not None:
                with log.open("a", encoding="utf-8") as handle:
                    handle.write(line + "\n")
    return ran


def row(one: Ran) -> dict[str, Any]:
    """One question's result as plain JSON: what was answered, how it scored, what it cost."""
    result, outcome, question = one.result, one.outcome, one.question
    scores = [c.rerank_score for c in result.ranked if c.rerank_score is not None]
    return {
        "id": question.id,
        "kind": question.kind,
        "subkind": question.subkind,
        "answer": result.answer,
        "refused_by": result.refused_by,
        "citations": result.checks.citations,
        "flagged": outcome.flagged,
        "contains_fact": outcome.contains_fact,
        "cited_covering": outcome.cited_covering,
        "evidence_in_front": outcome.evidence_in_front,
        "evidence_rank": one.evidence_rank,
        "correct": outcome.correct,
        "fact_correct": outcome.fact_correct,
        "best_rerank_score": max(scores) if scores else None,
        "student_calls": result.student_calls,
        "prompt_tokens": result.prompt_tokens,
        "answer_prompt_tokens": result.answer_prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "timings_ms": {stage: round(ms, 1) for stage, ms in result.timings_ms.items()},
        "total_ms": round(sum(result.timings_ms.values()), 1),
        "queries": [{"source": query.source, "text": query.text} for query in result.queries],
        "quotes": result.quotes,
        "examples_used": result.examples_used,
        "used_chunks": [candidate.chunk_id for candidate in result.used],
    }


def outcome_from_row(data: dict[str, Any]) -> Outcome:
    return Outcome(
        id=str(data["id"]),
        kind=str(data["kind"]),
        answerable=data["kind"] != "unanswerable",
        refused=data["refused_by"] is not None,
        contains_fact=bool(data["contains_fact"]),
        cited_covering=bool(data["cited_covering"]),
        flagged=bool(data["flagged"]),
        evidence_in_front=bool(data["evidence_in_front"]),
    )
