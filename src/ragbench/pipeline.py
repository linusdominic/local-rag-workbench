"""One question, end to end: embed, search, rerank, decide whether to abstain, answer, check.

`retrieve` stops before the answer model and is what the retrieval evaluation calls.
`ask` goes on to the answer. Both return everything they did: every candidate with its
rank and score at each stage, the time each stage took, the SQL and the prompt.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import Any

import psycopg

from ragbench.abstain import AbstainDecision, decide, signal_name
from ragbench.answer import REFUSAL, SYSTEM_PROMPT, AnswerChecks, Excerpt, build_user_prompt, check_answer
from ragbench.models import AnswerModel, Embedder, ModelServerError, Reranker
from ragbench.retrieval import SEARCH_MODES, Candidate, search
from ragbench.tuned import Tuned

# Excerpts are dropped from the end of the prompt until their stored token counts fit this
# budget, which leaves room in the answer model's 8192-token context for the instructions,
# the question and the answer.
EXCERPT_TOKEN_BUDGET = 5500


@dataclass(frozen=True)
class RetrievalConfig:
    chunking: str = "section"
    search: str = "hybrid"
    rerank: bool = True
    candidates: int = 30
    final_k: int = 5
    rrf_k: int = 60
    document: str | None = None
    abstain: bool = True
    exact: bool = False
    ef_search: int = 100

    def validate(self) -> None:
        if self.search not in SEARCH_MODES:
            raise ValueError(f"search must be one of {', '.join(SEARCH_MODES)}")
        if not 1 <= self.candidates <= 200:
            raise ValueError("candidates must be between 1 and 200")
        if not 1 <= self.final_k <= self.candidates:
            raise ValueError("final_k must be between 1 and candidates")
        if not 1 <= self.rrf_k <= 1000:
            raise ValueError("rrf_k must be between 1 and 1000")


def default_config(tuned: Tuned, **overrides: Any) -> RetrievalConfig:
    base = RetrievalConfig(candidates=tuned.candidates, final_k=tuned.final_k, rrf_k=tuned.rrf_k)
    return replace(base, **overrides)


@dataclass
class Deps:
    connection: psycopg.Connection[tuple[object, ...]]
    embedder: Embedder
    reranker: Reranker
    answer_model: AnswerModel
    tuned: Tuned
    titles: dict[str, str] = field(default_factory=dict)


@dataclass
class RetrievalTrace:
    question: str
    config: RetrievalConfig
    ranked: list[Candidate]  # final order: reranked when reranking is on, fused order otherwise
    timings_ms: dict[str, float]
    sql: str
    sql_parameters: dict[str, Any]
    sql_settings: tuple[str, ...]
    decision: AbstainDecision | None


@dataclass
class AskResult:
    trace: RetrievalTrace
    answer: str
    refused_by: str | None  # "retrieval" (code, before the model), "model", or None
    checks: AnswerChecks
    used: list[Candidate]  # the excerpts in the prompt, in citation order
    system_prompt: str | None
    user_prompt: str | None
    prompt_tokens: int
    completion_tokens: int

    @property
    def timings_ms(self) -> dict[str, float]:
        return self.trace.timings_ms


def best_signal(candidates: list[Candidate], signal: str) -> float | None:
    if signal == "rerank":
        scores = [c.rerank_score for c in candidates if c.rerank_score is not None]
    elif signal == "dense":
        scores = [c.dense_score for c in candidates if c.dense_score is not None]
    else:
        scores = [c.keyword_score for c in candidates if c.keyword_score is not None]
    return max(scores) if scores else None


def retrieve(question: str, config: RetrievalConfig, deps: Deps) -> RetrievalTrace:
    config.validate()
    timings: dict[str, float] = {}
    embedding: list[float] | None = None
    if config.search != "keyword":
        started = time.perf_counter()
        embedding = deps.embedder.embed([question])[0]
        timings["embed"] = (time.perf_counter() - started) * 1000.0
    result = search(
        deps.connection,
        config.search,
        question,
        embedding,
        strategy=config.chunking,
        candidates=config.candidates,
        rrf_k=config.rrf_k,
        document=config.document,
        exact=config.exact,
        ef_search=config.ef_search,
    )
    timings["search"] = result.milliseconds
    ranked = list(result.candidates)
    if config.rerank and ranked:
        started = time.perf_counter()
        scores = deps.reranker.score(question, [candidate.text_for_models for candidate in ranked])
        timings["rerank"] = (time.perf_counter() - started) * 1000.0
        for candidate, score in zip(ranked, scores, strict=True):
            candidate.rerank_score = score
        ranked.sort(key=lambda c: (-(c.rerank_score or 0.0), c.fused_rank))
        for position, candidate in enumerate(ranked, start=1):
            candidate.rerank_rank = position
    decision: AbstainDecision | None = None
    if config.abstain:
        cutoff = deps.tuned.cutoff_for(config.chunking, config.search, config.rerank)
        if cutoff is not None:
            signal = signal_name(config.search, config.rerank)
            decision = decide(signal, best_signal(ranked, signal), cutoff)
    return RetrievalTrace(
        question=question,
        config=config,
        ranked=ranked,
        timings_ms=timings,
        sql=result.sql,
        sql_parameters=result.parameters,
        sql_settings=result.settings,
        decision=decision,
    )


def _excerpts(used: list[Candidate], titles: dict[str, str]) -> list[Excerpt]:
    return [
        Excerpt(
            number=number,
            document_title=titles.get(candidate.document_id, candidate.document_id),
            section_path=candidate.section_path,
            page_start=candidate.page_start,
            page_end=candidate.page_end,
            text=candidate.body,
        )
        for number, candidate in enumerate(used, start=1)
    ]


def select_excerpts(ranked: list[Candidate], final_k: int, budget: int = EXCERPT_TOKEN_BUDGET) -> list[Candidate]:
    """The top final_k candidates, cut short if their stored token counts exceed the budget."""
    used: list[Candidate] = []
    total = 0
    for candidate in ranked[:final_k]:
        if used and total + candidate.tokens > budget:
            break
        used.append(candidate)
        total += candidate.tokens
    return used


def answer(trace: RetrievalTrace, deps: Deps, force_model: bool = False) -> AskResult:
    """Generate and check the answer for a finished retrieval.

    force_model=True calls the model even when the abstention rule says to refuse. The
    evaluation uses it to count the model's own refusals separately from the rule's.
    """
    used = select_excerpts(trace.ranked, trace.config.final_k)
    refuse = trace.decision is not None and trace.decision.abstain
    if not used or (refuse and not force_model):
        return AskResult(
            trace=trace,
            answer=REFUSAL,
            refused_by="retrieval",
            checks=check_answer(REFUSAL, 0),
            used=[],
            system_prompt=None,
            user_prompt=None,
            prompt_tokens=0,
            completion_tokens=0,
        )
    started = time.perf_counter()
    while True:
        user_prompt = build_user_prompt(trace.question, _excerpts(used, deps.titles))
        try:
            completion = deps.answer_model.complete(SYSTEM_PROMPT, user_prompt)
            break
        except ModelServerError as error:
            # The prompt did not fit the model's context: drop the lowest-ranked excerpt and try again.
            if len(used) > 1 and "context" in str(error).lower():
                used = used[:-1]
                continue
            raise
    trace.timings_ms["generate"] = (time.perf_counter() - started) * 1000.0
    checks = check_answer(completion.text, len(used))
    return AskResult(
        trace=trace,
        answer=completion.text,
        refused_by="model" if checks.refusal else None,
        checks=checks,
        used=used,
        system_prompt=SYSTEM_PROMPT,
        user_prompt=user_prompt,
        prompt_tokens=completion.prompt_tokens,
        completion_tokens=completion.completion_tokens,
    )


def ask(question: str, config: RetrievalConfig, deps: Deps) -> AskResult:
    return answer(retrieve(question, config, deps), deps)


def load_titles(connection: psycopg.Connection[tuple[object, ...]]) -> dict[str, str]:
    with connection.cursor() as cursor:
        cursor.execute("SELECT id, title FROM documents ORDER BY id")
        titles = {str(row[0]): str(row[1]) for row in cursor.fetchall()}
    connection.rollback()
    return titles


def candidate_payload(candidate: Candidate, cited_as: int | None) -> dict[str, Any]:
    return {
        "chunk_id": candidate.chunk_id,
        "cited_as": cited_as,
        "document": candidate.document_id,
        "section_path": candidate.section_path,
        "page_start": candidate.page_start,
        "page_end": candidate.page_end,
        "char_start": candidate.char_start,
        "char_end": candidate.char_end,
        "tokens": candidate.tokens,
        "text": candidate.body,
        "dense_rank": candidate.dense_rank,
        "dense_score": candidate.dense_score,
        "keyword_rank": candidate.keyword_rank,
        "keyword_score": candidate.keyword_score,
        "fused_rank": candidate.fused_rank,
        "fused_score": candidate.fused_score,
        "rerank_rank": candidate.rerank_rank,
        "rerank_score": candidate.rerank_score,
    }


def result_payload(result: AskResult, show: int = 10) -> dict[str, Any]:
    """The JSON shape returned by POST /ask and printed by the CLI."""
    trace = result.trace
    cited = {candidate.chunk_id: number for number, candidate in enumerate(result.used, start=1)}
    decision = trace.decision
    timings = {stage: round(ms, 1) for stage, ms in trace.timings_ms.items()}
    return {
        "question": trace.question,
        "answer": result.answer,
        "refused_by": result.refused_by,
        "abstention": None
        if decision is None
        else {
            "abstain": decision.abstain,
            "signal": decision.signal,
            "score": decision.score,
            "cutoff": decision.cutoff,
        },
        "checks": result.checks.as_dict(),
        "config": {
            "chunking": trace.config.chunking,
            "search": trace.config.search,
            "rerank": trace.config.rerank,
            "candidates": trace.config.candidates,
            "final_k": trace.config.final_k,
            "rrf_k": trace.config.rrf_k,
            "document": trace.config.document,
            "abstain": trace.config.abstain,
        },
        "excerpts": [candidate_payload(c, cited.get(c.chunk_id)) for c in trace.ranked[: max(show, len(result.used))]],
        "timings_ms": {**timings, "total": round(sum(trace.timings_ms.values()), 1)},
        "sql": {"statement": trace.sql, "parameters": trace.sql_parameters, "settings": list(trace.sql_settings)},
        "prompt": None if result.user_prompt is None else {"system": result.system_prompt, "user": result.user_prompt},
        "usage": {"prompt_tokens": result.prompt_tokens, "completion_tokens": result.completion_tokens},
    }
