"""Choose the retrieval settings again, on the practice validation questions and the dev split.

The base build chose its settings on the dev split alone. The harness chooses them again
on more questions, one decision at a time, and records what was tried and what each
choice was worth. The test split is not an input.

1. chunking x search mode x access path (HNSW with ef_search 100 or 400, or an exact scan),
   by how often the evidence is in the top 5 after reranking; ties go to the higher
   MRR@10 and then to the cheaper access path;
2. the number of candidates N the reranker reads (30 to 200), by how often the evidence
   is in the top 5 after reranking; ties go to the smaller N, because the reranker's time
   grows in step with N;
3. the number of excerpts K in the prompt, by end-to-end accuracy; ties go to the
   smaller K;
4. the refusal cut-off on the best reranker score: chosen with the base rule (at most 5%
   of answerable questions refused), then kept only if accuracy with it is higher than
   without it.

The reranker stays on in every combination.
"""

from __future__ import annotations

import datetime
from collections.abc import Callable, Sequence
from dataclasses import replace
from typing import Any

from ragbench.abstain import choose_cutoff
from ragbench.evalset import Question
from ragbench.pipeline import Deps, retrieve
from ragbench.scoring import Span, first_full_rank, hit_at, mean, reciprocal_rank
from ragbench.teach.playbook import Playbook, RetrievalSettings
from ragbench.teach.runner import Ran, run_questions
from ragbench.teach.student import prepare, retrieval_config

CHUNKINGS = ("section", "page_window")
SEARCHES = ("dense", "hybrid")
ACCESS_PATHS: tuple[tuple[bool, int], ...] = ((False, 100), (False, 400), (True, 100))  # (exact, ef_search)
CANDIDATE_COUNTS = (30, 50, 100, 150, 200)
EXCERPT_COUNTS = (5, 8, 10)

Evaluate = Callable[[Playbook, Sequence[Question]], list[Ran]]


def evidence_ranks(
    deps: Deps, questions: Sequence[Question], gold: dict[str, list[Span]], settings: RetrievalSettings
) -> list[int | None]:
    """Rank of the evidence after reranking, for every answerable question, with the question as the only query."""
    config = replace(retrieval_config(settings), abstain=False)
    ranks: list[int | None] = []
    for question in questions:
        trace = retrieve(question.question, config, deps)
        ranked = [Span(c.document_id, c.char_start, c.char_end) for c in trace.ranked]
        ranks.append(first_full_rank(ranked, gold[question.id], need_all=question.needs_all_evidence))
    return ranks


def retrieval_measures(ranks: Sequence[int | None]) -> dict[str, float | int]:
    return {
        "questions": len(ranks),
        "hit_at_1": round(mean([float(hit_at(rank, 1)) for rank in ranks]), 4),
        "hit_at_5": round(mean([float(hit_at(rank, 5)) for rank in ranks]), 4),
        "hit_at_8": round(mean([float(hit_at(rank, 8)) for rank in ranks]), 4),
        "hit_at_10": round(mean([float(hit_at(rank, 10)) for rank in ranks]), 4),
        "mrr_at_10": round(mean([reciprocal_rank(rank) for rank in ranks]), 4),
    }


def _access_cost(settings: RetrievalSettings) -> int:
    return 10_000 if settings.exact else settings.ef_search


def choose_settings(
    deps: Deps,
    base: Playbook,
    questions: Sequence[Question],
    gold: dict[str, list[Span]],
    evaluate: Evaluate,
    say: Callable[[str], None] = print,
) -> tuple[RetrievalSettings, dict[str, Any]]:
    answerable = [question for question in questions if question.answerable]
    start = base.retrieval
    steps: list[dict[str, Any]] = []

    # 1. chunking, search mode, access path
    tried = []
    for chunking in CHUNKINGS:
        for search in SEARCHES:
            for exact, ef_search in ACCESS_PATHS:
                settings = replace(start, chunking=chunking, search=search, exact=exact, ef_search=ef_search)
                measures = retrieval_measures(evidence_ranks(deps, answerable, gold, settings))
                tried.append((settings, measures))
                say(
                    f"settings: {settings.label():<70} hit@5 {measures['hit_at_5']:.3f}  "
                    f"MRR@10 {measures['mrr_at_10']:.3f}"
                )
    best, _ = max(tried, key=lambda pair: (pair[1]["hit_at_5"], pair[1]["mrr_at_10"], -_access_cost(pair[0])))
    steps.append(
        {
            "step": "chunking, search mode and access path",
            "measure": "evidence in the top 5 after reranking, then MRR@10, then the cheaper access path",
            "tried": [{"settings": s.label(), **m, "chosen": s == best} for s, m in tried],
        }
    )

    # 2. candidates N
    tried = []
    for count in CANDIDATE_COUNTS:
        settings = replace(best, candidates=count)
        measures = retrieval_measures(evidence_ranks(deps, answerable, gold, settings))
        tried.append((settings, measures))
        say(f"settings: N={count:<4} hit@5 {measures['hit_at_5']:.3f}  hit@10 {measures['hit_at_10']:.3f}")
    best, _ = max(tried, key=lambda pair: (pair[1]["hit_at_5"], -pair[0].candidates))
    steps.append(
        {
            "step": "candidates read by the reranker (N)",
            "measure": "evidence in the top 5 after reranking, then the smaller N",
            "tried": [{"candidates": s.candidates, **m, "chosen": s == best} for s, m in tried],
        }
    )

    def accuracy(settings: RetrievalSettings) -> tuple[int, list[Ran]]:
        ran = evaluate(replace(base, retrieval=settings), questions)
        return sum(1 for one in ran if one.outcome.correct), ran

    # 3. excerpts K, with no cut-off so that the two decisions do not mix
    scored = []
    runs: dict[int, list[Ran]] = {}
    for count in EXCERPT_COUNTS:
        settings = replace(best, final_k=count, use_cutoff=False, cutoff=None)
        correct, runs[count] = accuracy(settings)
        in_front = sum(1 for one in runs[count] if one.outcome.evidence_in_front)
        scored.append((settings, correct, in_front))
        say(
            f"settings: K={count:<3} correct {correct}/{len(questions)}  evidence in front {in_front}/{len(answerable)}"
        )
    best, best_correct, _ = max(scored, key=lambda triple: (triple[1], -triple[0].final_k))
    steps.append(
        {
            "step": "excerpts in the prompt (K)",
            "measure": "end-to-end accuracy with no cut-off, then the smaller K",
            "tried": [
                {
                    "final_k": s.final_k,
                    "correct": c,
                    "questions": len(questions),
                    "accuracy": round(c / len(questions), 4),
                    "answerable_with_evidence_in_front": f,
                    "chosen": s == best,
                }
                for s, c, f in scored
            ],
        }
    )

    # 4. the cut-off
    ran = runs[best.final_k]
    signals = {one.question.id: _best_score(one) for one in ran}
    answerable_scores = [signals[q.id] for q in questions if q.answerable]
    unanswerable_scores = [signals[q.id] for q in questions if not q.answerable]
    cutoff_step: dict[str, Any] = {
        "step": "refusal cut-off on the best reranker score",
        "measure": "end-to-end accuracy with the cut-off against without it; a tie keeps no cut-off",
        "without_cutoff": {"correct": best_correct, "questions": len(questions)},
    }
    if unanswerable_scores and answerable_scores:
        cutoff = round(choose_cutoff(answerable_scores, unanswerable_scores), 6)
        with_rule = replace(best, use_cutoff=True, cutoff=cutoff)
        correct_with, _ = accuracy(with_rule)
        say(f"settings: cut-off {cutoff:.4f}: correct {correct_with} against {best_correct} without it")
        cutoff_step["with_cutoff"] = {"cutoff": cutoff, "correct": correct_with, "questions": len(questions)}
        if correct_with > best_correct:
            best = with_rule
    cutoff_step["chosen"] = "cut-off" if best.use_cutoff else "no cut-off"
    steps.append(cutoff_step)

    log = {
        "generated": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "questions": {
            "all": len(questions),
            "answerable": len(answerable),
            "practice_validation": sum(1 for q in questions if q.split == "validation"),
            "base_dev": sum(1 for q in questions if q.split == "dev"),
        },
        "start": start.label(),
        "steps": steps,
        "chosen": best.label(),
    }
    return best, log


def _best_score(one: Ran) -> float | None:
    scores = [c.rerank_score for c in one.result.ranked if c.rerank_score is not None]
    return max(scores) if scores else None


def evaluator(deps: Deps, gold: dict[str, list[Span]], label: str = "student") -> Evaluate:
    """Run questions through a playbook on the real stack. Repeated model calls come from the disk cache."""

    def evaluate(playbook: Playbook, questions: Sequence[Question]) -> list[Ran]:
        return run_questions(deps, questions, gold, prepare(playbook, deps.embedder), f"{label} {playbook.version}")

    return evaluate
