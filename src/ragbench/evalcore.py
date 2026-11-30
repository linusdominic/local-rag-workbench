"""What the tuning run and the evaluation run share: gold spans, cached model calls, metrics.

Nothing here knows which split it is given. tune.py passes the dev questions and
evaluate.py the test questions.
"""

from __future__ import annotations

from collections.abc import Iterable, Sequence
from dataclasses import dataclass, replace

from ragbench.config import Settings
from ragbench.evalset import ANSWERABLE_KINDS, Question, load_questions, locate_evidence
from ragbench.models import Embedder, Reranker
from ragbench.parse import corpus_documents, file_sha256, load_document
from ragbench.pipeline import Deps, RetrievalConfig, RetrievalTrace, retrieve
from ragbench.scoring import (
    Span,
    bootstrap_interval,
    first_full_rank,
    hit_at,
    mcnemar_exact,
    mean,
    paired_bootstrap_interval,
    percentile,
    reciprocal_rank,
)

CHUNKINGS = ("page_window", "section")
SEARCHES = ("dense", "keyword", "hybrid")
BASELINE = ("page_window", "dense", False)
FULL = ("section", "hybrid", True)
SIGNIFICANCE = 0.05


@dataclass(frozen=True)
class EvalSet:
    questions: list[Question]  # every question whose evidence was located (and every unanswerable one)
    gold: dict[str, list[Span]]
    skipped: list[str]  # ids whose evidence quote is not in this download of the PDFs
    snapshot_matches: bool

    def split(self, name: str) -> list[Question]:
        return [question for question in self.questions if question.split == name]


def load_eval_set(settings: Settings) -> EvalSet:
    texts: dict[str, str] = {}
    matches = True
    for document in corpus_documents(settings):
        digest = file_sha256(settings.corpus_dir / document.file_name)
        matches = matches and digest == document.sha256
        texts[document.id] = load_document(settings, document, digest).text
    kept: list[Question] = []
    gold: dict[str, list[Span]] = {}
    skipped: list[str] = []
    for question in load_questions(set(texts)):
        located = locate_evidence(question, texts)
        if located is None:
            skipped.append(question.id)
            continue
        kept.append(question)
        gold[question.id] = [Span(document, start, end) for document, start, end in located]
    return EvalSet(questions=kept, gold=gold, skipped=skipped, snapshot_matches=matches)


class CachingEmbedder:
    """One embedding per distinct text for the length of a run."""

    def __init__(self, inner: Embedder) -> None:
        self._inner = inner
        self._cache: dict[str, list[float]] = {}

    def embed(self, texts: list[str]) -> list[list[float]]:
        missing = [text for text in dict.fromkeys(texts) if text not in self._cache]
        if missing:
            for text, vector in zip(missing, self._inner.embed(missing), strict=True):
                self._cache[text] = vector
        return [self._cache[text] for text in texts]


class CachingReranker:
    """One score per distinct (question, excerpt) for the length of a run.

    The same excerpt is a candidate under several configurations. Each pair is scored in a
    request of its own, so a score never depends on which other excerpts were candidates,
    and a second run asks the model exactly the same things.
    """

    def __init__(self, inner: Reranker) -> None:
        self._inner = inner
        self._cache: dict[tuple[str, str], float] = {}
        self.calls = 0

    def score(self, query: str, documents: list[str]) -> list[float]:
        for document in documents:
            if (query, document) not in self._cache:
                self._cache[(query, document)] = self._inner.score(query, [document])[0]
                self.calls += 1
        return [self._cache[(query, document)] for document in documents]


def config_for(deps: Deps, chunking: str, search: str, rerank: bool, **overrides: object) -> RetrievalConfig:
    base = RetrievalConfig(
        chunking=chunking,
        search=search,
        rerank=rerank,
        candidates=deps.tuned.candidates,
        final_k=deps.tuned.final_k,
        rrf_k=deps.tuned.rrf_k,
        abstain=False,
    )
    return replace(base, **overrides)  # type: ignore[arg-type]


def run_retrieval(deps: Deps, questions: Iterable[Question], config: RetrievalConfig) -> dict[str, RetrievalTrace]:
    return {question.id: retrieve(question.question, config, deps) for question in questions}


def rank_of(question: Question, trace: RetrievalTrace, gold: dict[str, list[Span]]) -> int | None:
    ranked = [Span(c.document_id, c.char_start, c.char_end) for c in trace.ranked]
    return first_full_rank(ranked, gold[question.id], need_all=question.needs_all_evidence)


@dataclass(frozen=True)
class Scores:
    """Per-question outcomes of one configuration, in the order of `ids`."""

    ids: tuple[str, ...]
    kinds: tuple[str, ...]
    ranks: tuple[int | None, ...]

    def hits(self, k: int, kind: str | None = None) -> list[int]:
        return [hit_at(rank, k) for rank, q_kind in zip(self.ranks, self.kinds, strict=True) if kind in (None, q_kind)]

    def reciprocal_ranks(self, kind: str | None = None) -> list[float]:
        return [
            reciprocal_rank(rank) for rank, q_kind in zip(self.ranks, self.kinds, strict=True) if kind in (None, q_kind)
        ]

    def summary(self, kind: str | None = None) -> dict[str, float | int | list[float]]:
        hits5 = self.hits(5, kind)
        low, high = bootstrap_interval([float(x) for x in hits5])
        return {
            "questions": len(hits5),
            "hit_at_1": round(mean([float(x) for x in self.hits(1, kind)]), 4),
            "hit_at_5": round(mean([float(x) for x in hits5]), 4),
            "hit_at_5_ci95": [round(low, 4), round(high, 4)],
            "mrr_at_10": round(mean(self.reciprocal_ranks(kind)), 4),
        }

    def report(self) -> dict[str, object]:
        return {
            "overall": self.summary(),
            "by_kind": {kind: self.summary(kind) for kind in ANSWERABLE_KINDS if kind in self.kinds},
        }


def score(questions: Sequence[Question], traces: dict[str, RetrievalTrace], gold: dict[str, list[Span]]) -> Scores:
    answerable = [question for question in questions if question.answerable]
    return Scores(
        ids=tuple(question.id for question in answerable),
        kinds=tuple(question.kind for question in answerable),
        ranks=tuple(rank_of(question, traces[question.id], gold) for question in answerable),
    )


def compare(a: Scores, b: Scores, kind: str | None = None) -> dict[str, object]:
    """Paired comparison of b against a on the same questions: hit@5 (exact McNemar) and MRR@10."""
    if a.ids != b.ids:
        raise ValueError("the two configurations were not run on the same questions")
    hits_a = a.hits(5, kind)
    hits_b = b.hits(5, kind)
    only_a, only_b, p_value = mcnemar_exact(hits_a, hits_b)
    hit_low, hit_high = paired_bootstrap_interval([float(x) for x in hits_a], [float(x) for x in hits_b])
    rr_a = a.reciprocal_ranks(kind)
    rr_b = b.reciprocal_ranks(kind)
    mrr_low, mrr_high = paired_bootstrap_interval(rr_a, rr_b)
    return {
        "questions": len(hits_a),
        "hit_at_5_a": round(mean([float(x) for x in hits_a]), 4),
        "hit_at_5_b": round(mean([float(x) for x in hits_b]), 4),
        "hit_at_5_difference": round(mean([float(x) for x in hits_b]) - mean([float(x) for x in hits_a]), 4),
        "hit_at_5_difference_ci95": [round(hit_low, 4), round(hit_high, 4)],
        "only_a_hit": only_a,
        "only_b_hit": only_b,
        "mcnemar_p": round(p_value, 4),
        "significant": p_value < SIGNIFICANCE,
        "mrr_at_10_a": round(mean(rr_a), 4),
        "mrr_at_10_b": round(mean(rr_b), 4),
        "mrr_at_10_difference": round(mean(rr_b) - mean(rr_a), 4),
        "mrr_at_10_difference_ci95": [round(mrr_low, 4), round(mrr_high, 4)],
        "mrr_significant": mrr_low > 0 or mrr_high < 0,
    }


def quantile(values: Sequence[float], q: float) -> float:
    return percentile(sorted(values), q)
