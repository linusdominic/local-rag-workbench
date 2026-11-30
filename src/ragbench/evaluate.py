"""The evaluation. Everything here is measured on the TEST split.

    python -m ragbench.evaluate                  # writes results/eval.json and results/eval.md
    python -m ragbench.evaluate --retrieval-only --compare results/eval.json
                                                 # re-runs retrieval and abstention and checks they are unchanged

The settings (section chunk size, candidate counts, fusion constant, cut-offs) come from
config/retrieval.json, which `make tune` wrote from the dev split. Nothing is chosen here.

Five parts:

1. Retrieval for every combination of chunking x search x rerank: hit@1, hit@5, MRR@10
   over the answerable questions, overall and by kind, with a bootstrap interval on hit@5
   and paired tests between the configurations the four questions compare.
2. Abstention at the dev-chosen cut-off, for the full configuration and for the baseline.
3. Answers for the same two configurations.
4. Latency per stage, and how long ingest took.
5. The HNSW index against an exact scan.
"""

from __future__ import annotations

import argparse
import datetime
import json
import platform
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any

import psycopg

from ragbench.abstain import decide, signal_name
from ragbench.config import Settings, load_settings
from ragbench.db import connect, vector_literal
from ragbench.evalcore import (
    BASELINE,
    CHUNKINGS,
    FULL,
    SEARCHES,
    CachingEmbedder,
    CachingReranker,
    EvalSet,
    Scores,
    compare,
    config_for,
    load_eval_set,
    quantile,
    run_retrieval,
    score,
)
from ragbench.evalset import ANSWERABLE_KINDS, Question, contains_expected_fact
from ragbench.models import LlamaAnswerModel, LlamaEmbedder, LlamaReranker
from ragbench.pipeline import AskResult, Deps, RetrievalTrace, answer, best_signal, load_titles, retrieve
from ragbench.report import write_eval_report
from ragbench.retrieval import DENSE_SQL, EXACT_SETTINGS, HNSW_SETTINGS, HYBRID_SQL
from ragbench.scoring import Span, covers
from ragbench.tuned import config_key, load_tuned

Connection = psycopg.Connection[tuple[object, ...]]
HNSW_EF_SEARCH_VALUES = (40, 100, 200, 400)


def share(count: int, total: int) -> float:
    return round(count / total, 4) if total else 0.0


# --- 1. retrieval ---------------------------------------------------------------------


def evaluate_retrieval(
    deps: Deps, test: list[Question], evalset: EvalSet
) -> tuple[dict[str, Any], dict[str, dict[str, RetrievalTrace]]]:
    answerable = [question for question in test if question.answerable]
    scores: dict[str, Scores] = {}
    traces: dict[str, dict[str, RetrievalTrace]] = {}
    for chunking in CHUNKINGS:
        for search in SEARCHES:
            for rerank in (False, True):
                key = config_key(chunking, search, rerank)
                traces[key] = run_retrieval(deps, test, config_for(deps, chunking, search, rerank))
                scores[key] = score(answerable, traces[key], evalset.gold)
                overall = scores[key].summary()
                print(
                    f"eval: {key:<34} hit@1 {overall['hit_at_1']:.3f}  hit@5 {overall['hit_at_5']:.3f}  "
                    f"MRR@10 {overall['mrr_at_10']:.3f}"
                )

    def pair(
        name: str, question: str, a: tuple[str, str, bool], b: tuple[str, str, bool], kind: str | None = None
    ) -> dict[str, Any] | None:
        if kind is not None and kind not in scores[config_key(*a)].kinds:
            return None  # no question of this kind was located in this download of the PDFs
        return {
            "name": name,
            "question": question,
            "a": config_key(*a),
            "b": config_key(*b),
            "kind": kind or "all",
            **compare(scores[config_key(*a)], scores[config_key(*b)], kind),
        }

    candidates = [
        pair("chunking, dense only", "1", ("page_window", "dense", False), ("section", "dense", False)),
        pair("chunking, hybrid", "1", ("page_window", "hybrid", False), ("section", "hybrid", False)),
        pair("chunking, hybrid + rerank", "1", ("page_window", "hybrid", True), ("section", "hybrid", True)),
        pair("keyword beside dense, all kinds", "2", ("section", "dense", False), ("section", "hybrid", False)),
        pair(
            "keyword beside dense, exact terms",
            "2",
            ("section", "dense", False),
            ("section", "hybrid", False),
            "exact_term",
        ),
        pair(
            "keyword beside dense, paraphrases",
            "2",
            ("section", "dense", False),
            ("section", "hybrid", False),
            "paraphrase",
        ),
        pair(
            "keyword alone against dense, exact terms",
            "2",
            ("section", "dense", False),
            ("section", "keyword", False),
            "exact_term",
        ),
        pair("keyword beside dense, after rerank", "2", ("section", "dense", True), ("section", "hybrid", True)),
        pair("reranker on hybrid", "3", ("section", "hybrid", False), ("section", "hybrid", True)),
        pair("reranker on dense", "3", ("section", "dense", False), ("section", "dense", True)),
        pair("reranker on the baseline chunks", "3", ("page_window", "dense", False), ("page_window", "dense", True)),
        pair("full configuration against the baseline", "all", BASELINE, FULL),
    ]
    report = {
        "questions": len(answerable),
        "configs": {key: value.report() for key, value in scores.items()},
        "ranks": {key: dict(zip(value.ids, value.ranks, strict=True)) for key, value in scores.items()},
        "comparisons": [comparison for comparison in candidates if comparison is not None],
    }
    return report, traces


# --- 2 and 3. abstention and answers --------------------------------------------------------


def cited_evidence(question: Question, result: AskResult, gold: list[Span]) -> bool:
    """Did the answer cite excerpts that cover the evidence (all of it for a multi-section question)?"""
    cited = [result.used[n - 1] for n in result.checks.citations if 1 <= n <= len(result.used)]
    spans = [Span(c.document_id, c.char_start, c.char_end) for c in cited]
    found = [any(covers(span, quote) for span in spans) for quote in gold]
    return all(found) if question.needs_all_evidence else any(found)


def evaluate_answers(
    deps: Deps,
    test: list[Question],
    evalset: EvalSet,
    traces: dict[str, RetrievalTrace],
    key: str,
    ranks: dict[str, int | None],
) -> tuple[dict[str, Any], dict[str, Any], list[float], list[dict[str, Any]]]:
    """Run the answer stage for one configuration. Returns (abstention, answers, generate ms, per-question rows)."""
    cutoff = deps.tuned.cutoffs[key]
    _, search, rerank_label = key.split("/")
    rerank = rerank_label == "rerank"
    signal = signal_name(search, rerank)
    rows: list[dict[str, Any]] = []
    generate_ms: list[float] = []
    for question in test:
        trace = traces[question.id]
        trace.decision = decide(signal, best_signal(trace.ranked, signal), cutoff)
        trace.timings_ms.pop("generate", None)
        # The model is called for every question, also the ones the rule refuses, so that the
        # two layers can be counted separately. The product path stops at the rule.
        result = answer(trace, deps, force_model=True)
        if "generate" in trace.timings_ms:
            generate_ms.append(trace.timings_ms["generate"])
        rule_refuses = trace.decision.abstain or not trace.ranked
        row: dict[str, Any] = {
            "id": question.id,
            "kind": question.kind,
            "subkind": question.subkind,
            "signal": trace.decision.score,
            "refused_by_rule": rule_refuses,
            "refused_by_model": result.checks.refusal,
            "flagged": result.checks.flagged,
            "flag_reasons": [
                name
                for name, raised in (
                    ("no_citation", result.checks.no_citation),
                    ("only_citations", result.checks.only_citations),
                    ("invalid_citation", bool(result.checks.invalid_citations)),
                    ("refusal_with_citation", result.checks.refusal_with_citation),
                )
                if raised
            ],
            "answer": result.answer,
        }
        if question.answerable:
            rank = ranks[question.id]
            row["evidence_in_prompt"] = rank is not None and rank <= len(result.used)
            row["contains_expected_fact"] = contains_expected_fact(result.answer, question.must_include)
            row["cited_evidence"] = cited_evidence(question, result, evalset.gold[question.id])
        rows.append(row)

    def outcome(group: list[dict[str, Any]]) -> dict[str, Any]:
        total = len(group)
        by_rule = sum(1 for r in group if r["refused_by_rule"])
        by_model = sum(1 for r in group if not r["refused_by_rule"] and r["refused_by_model"])
        answered = total - by_rule - by_model
        model_alone = sum(1 for r in group if r["refused_by_model"])
        return {
            "questions": total,
            "refused_before_the_model": by_rule,
            "refused_by_the_model": by_model,
            "answered": answered,
            "share_refused_before_the_model": share(by_rule, total),
            "share_refused_by_the_model": share(by_model, total),
            "share_answered": share(answered, total),
            "model_alone_refused": model_alone,
            "share_model_alone_refused": share(model_alone, total),
        }

    unanswerable = [r for r in rows if r["kind"] == "unanswerable"]
    answerable = [r for r in rows if r["kind"] != "unanswerable"]
    abstention = {
        "config": key,
        "signal": signal,
        "cutoff": cutoff,
        "unanswerable": outcome(unanswerable),
        "unanswerable_outside": outcome([r for r in unanswerable if r["subkind"] == "outside"]),
        "unanswerable_near_miss": outcome([r for r in unanswerable if r["subkind"] == "near_miss"]),
        "answerable": outcome(answerable),
        "answerable_refused_with_evidence_in_prompt": sum(
            1 for r in answerable if r["refused_by_rule"] and r["evidence_in_prompt"]
        ),
    }

    def answer_quality(group: list[dict[str, Any]]) -> dict[str, Any]:
        total = len(group)
        delivered = [r for r in group if not r["refused_by_rule"] and not r["refused_by_model"]]
        correct = sum(1 for r in delivered if r["contains_expected_fact"])
        cited = sum(1 for r in delivered if r["cited_evidence"])
        both = sum(1 for r in delivered if r["contains_expected_fact"] and r["cited_evidence"])
        flagged = sum(1 for r in delivered if r["flagged"])
        # What the model wrote for every question, also the ones the rule would have refused.
        model_correct = sum(1 for r in group if r["contains_expected_fact"])
        uncovered = [r for r in delivered if r["contains_expected_fact"] and not r["cited_evidence"]]
        reasons: dict[str, int] = {}
        for r in delivered:
            for reason in r["flag_reasons"]:
                reasons[reason] = reasons.get(reason, 0) + 1
        return {
            "fact_without_covering_citation": len(uncovered),
            "fact_without_covering_citation_but_evidence_in_prompt": sum(
                1 for r in uncovered if r["evidence_in_prompt"]
            ),
            "flag_reasons": dict(sorted(reasons.items())),
            "questions": total,
            "answered": len(delivered),
            "contains_expected_fact": correct,
            "cited_covering_excerpt": cited,
            "fact_and_covering_citation": both,
            "flagged_by_checks": flagged,
            "share_contains_expected_fact": share(correct, total),
            "share_cited_covering_excerpt": share(cited, total),
            "share_fact_and_covering_citation": share(both, total),
            "share_flagged_by_checks": share(flagged, total),
            "share_contains_expected_fact_without_the_rule": share(model_correct, total),
        }

    answers = {
        "config": key,
        "overall": answer_quality(answerable),
        "by_kind": {kind: answer_quality([r for r in answerable if r["kind"] == kind]) for kind in ANSWERABLE_KINDS},
    }
    return abstention, answers, generate_ms, rows


# --- 4. latency and ingest -------------------------------------------------------------------


def _subtree_uses_hnsw(node: dict[str, Any]) -> bool:
    if "hnsw" in str(node.get("Index Name", "")):
        return True
    return any(_subtree_uses_hnsw(child) for child in node.get("Plans", []))


def _find_full_join(node: dict[str, Any]) -> dict[str, Any] | None:
    if node.get("Join Type") == "Full":
        return node
    for child in node.get("Plans", []):
        found = _find_full_join(child)
        if found is not None:
            return found
    return None


def split_hybrid_statement(plan: dict[str, Any]) -> dict[str, float] | None:
    """Dense, keyword and fusion time of one hybrid statement, from its EXPLAIN (ANALYZE, FORMAT JSON) plan.

    The two inputs of the FULL OUTER JOIN are the dense list and the keyword list. Fusion is
    everything else in the statement: the join, the window function, the final join to chunks.
    """
    join = _find_full_join(plan["Plan"])
    if join is None or len(join.get("Plans", [])) != 2:
        return None
    dense_ms = keyword_ms = None
    for child in join["Plans"]:
        elapsed = float(child["Actual Total Time"]) * float(child.get("Actual Loops", 1))
        if _subtree_uses_hnsw(child):
            dense_ms = elapsed
        else:
            keyword_ms = elapsed
    if dense_ms is None or keyword_ms is None:
        return None
    total = float(plan["Execution Time"])
    return {"dense": dense_ms, "keyword": keyword_ms, "fuse": max(0.0, total - dense_ms - keyword_ms)}


def explain_hybrid(deps: Deps, question: str, embedding: list[float]) -> dict[str, float] | None:
    parameters = {
        "strategy": "section",
        "document": None,
        "candidates": deps.tuned.candidates,
        "embedding": vector_literal(embedding),
        "question": question,
        "rrf_k": deps.tuned.rrf_k,
    }
    with deps.connection.cursor() as cursor:
        for statement in HNSW_SETTINGS:
            cursor.execute(statement.encode())
        cursor.execute(("EXPLAIN (ANALYZE, FORMAT JSON) " + HYBRID_SQL).encode(), parameters)
        row = cursor.fetchone()
    deps.connection.rollback()
    assert row is not None
    plan = row[0]
    if isinstance(plan, str):
        plan = json.loads(plan)
    return split_hybrid_statement(plan[0])  # type: ignore[index]


def summarize(values: list[float]) -> dict[str, float | int]:
    if not values:
        return {"n": 0}
    return {
        "n": len(values),
        "p50_ms": round(quantile(values, 0.5), 2),
        "p95_ms": round(quantile(values, 0.95), 2),
        "mean_ms": round(sum(values) / len(values), 2),
    }


def evaluate_latency(settings: Settings, deps: Deps, test: list[Question], generate_ms: list[float]) -> dict[str, Any]:
    """Time each stage of the full configuration, one uncached pass over the test questions."""
    raw = Deps(
        connection=deps.connection,
        embedder=LlamaEmbedder(settings.embed_url),
        reranker=LlamaReranker(settings.rerank_url),
        answer_model=deps.answer_model,
        tuned=deps.tuned,
        titles=deps.titles,
    )
    config = config_for(raw, *FULL)
    for question in test[:3]:  # warm the servers and the database cache
        retrieve(question.question, config, raw)
    stages: dict[str, list[float]] = {name: [] for name in ("embed", "search", "rerank", "dense", "keyword", "fuse")}
    reranked_tokens: list[float] = []
    for question in test:
        trace = retrieve(question.question, config, raw)
        for name in ("embed", "search", "rerank"):
            stages[name].append(trace.timings_ms[name])
        reranked_tokens.append(float(sum(candidate.tokens for candidate in trace.ranked)))
        split = explain_hybrid(raw, question.question, raw.embedder.embed([question.question])[0])
        if split is not None:
            for name, value in split.items():
                stages[name].append(value)
    return {
        "config": config_key(*FULL),
        "questions": len(test),
        "candidates_reranked": deps.tuned.candidates,
        "mean_tokens_reranked": round(sum(reranked_tokens) / len(reranked_tokens)),
        "stages": {
            "embed": summarize(stages["embed"]),
            "dense": summarize(stages["dense"]),
            "keyword": summarize(stages["keyword"]),
            "fuse": summarize(stages["fuse"]),
            "search_statement": summarize(stages["search"]),
            "rerank": summarize(stages["rerank"]),
            "generate": summarize(generate_ms),
        },
        "note": (
            "embed, search_statement and rerank are wall-clock times around each call. dense, keyword and fuse "
            "split the one hybrid statement using the node times of EXPLAIN (ANALYZE); they are measured in a "
            "second execution of the statement and include the instrumentation overhead. generate is the answer "
            "model call for the questions of part 3."
        ),
    }


def ingest_report(connection: Connection) -> dict[str, Any]:
    rows = connection.execute(
        """
        SELECT strategy, sum(pages), sum(chunks_embedded), sum(tokens_embedded), sum(chunk_seconds), sum(embed_seconds)
        FROM (
            SELECT strategy, document_id, max(pages) AS pages, sum(chunks_embedded) AS chunks_embedded,
                   sum(tokens_embedded) AS tokens_embedded, sum(chunk_seconds) AS chunk_seconds,
                   sum(embed_seconds) AS embed_seconds
            FROM ingest_runs WHERE strategy IN ('page_window', 'section') GROUP BY strategy, document_id
        ) AS per_document
        GROUP BY strategy ORDER BY strategy
        """
    ).fetchall()
    connection.rollback()
    strategies = {}
    for strategy, pages, chunks, tokens, chunk_seconds, embed_seconds in rows:
        seconds = float(str(embed_seconds))
        embedded = int(str(chunks))
        strategies[str(strategy)] = {
            "pages": int(str(pages)),
            "chunks_embedded": embedded,
            "tokens_embedded": int(str(tokens)),
            "chunk_seconds": round(float(str(chunk_seconds)), 1),
            "embed_seconds": round(seconds, 1),
            "chunks_per_second": round(embedded / seconds, 1) if seconds else None,
            "tokens_per_second": round(int(str(tokens)) / seconds) if seconds else None,
        }
    return strategies


def corpus_report(connection: Connection) -> dict[str, Any]:
    documents = [
        {"id": str(r[0]), "title": str(r[1]), "sha256": str(r[2]), "pages": r[3], "chars": r[4], "sections": r[5]}
        for r in connection.execute("SELECT id, title, sha256, pages, chars, sections FROM documents ORDER BY id")
    ]
    chunks = {
        str(r[0]): {
            "chunks": int(str(r[1])),
            "mean_tokens": round(float(str(r[2])), 1),
            "median_tokens": round(float(str(r[3])), 1),
            "p95_tokens": round(float(str(r[4])), 1),
            "max_tokens": int(str(r[5])),
        }
        for r in connection.execute(
            "SELECT strategy, count(*), avg(tokens), percentile_cont(0.5) WITHIN GROUP (ORDER BY tokens), "
            "percentile_cont(0.95) WITHIN GROUP (ORDER BY tokens), max(tokens) "
            "FROM chunks WHERE strategy IN ('page_window', 'section') GROUP BY strategy ORDER BY strategy"
        )
    }
    connection.rollback()
    return {"documents": documents, "chunks": chunks}


# --- 5. HNSW against an exact scan ---------------------------------------------------------------


def dense_ids(
    connection: Connection, embedding: list[float], strategy: str, settings: tuple[str, ...]
) -> tuple[list[int], float]:
    parameters = {"strategy": strategy, "document": None, "candidates": 10, "embedding": vector_literal(embedding)}
    started = time.perf_counter()
    with connection.cursor() as cursor:
        for statement in settings:
            cursor.execute(statement.encode())
        cursor.execute(DENSE_SQL.encode(), parameters)
        ids = [int(str(row[0])) for row in cursor.fetchall()]
    connection.rollback()
    return ids, (time.perf_counter() - started) * 1000.0


def plan_uses_hnsw(connection: Connection, embedding: list[float], strategy: str, settings: tuple[str, ...]) -> bool:
    """Whether the planner answers the dense statement through the HNSW index under these settings."""
    parameters = {"strategy": strategy, "document": None, "candidates": 10, "embedding": vector_literal(embedding)}
    with connection.cursor() as cursor:
        for statement in settings:
            cursor.execute(statement.encode())
        cursor.execute(("EXPLAIN " + DENSE_SQL).encode(), parameters)
        plan = "\n".join(str(row[0]) for row in cursor.fetchall())
    connection.rollback()
    return "hnsw" in plan


def evaluate_hnsw(deps: Deps, questions: list[Question]) -> dict[str, Any]:
    """Recall@10 of the index against brute force, and the latency of both, over every evaluation question."""
    vectors = deps.embedder.embed([question.question for question in questions])
    answerable = [question.answerable for question in questions]
    report: dict[str, Any] = {
        "questions": len(questions),
        "answerable": sum(answerable),
        "unanswerable": len(answerable) - sum(answerable),
        "k": 10,
        "strategies": {},
    }
    for strategy in CHUNKINGS:
        for vector in vectors[:5]:  # warm the cache for both access paths
            dense_ids(deps.connection, vector, strategy, EXACT_SETTINGS)
            dense_ids(deps.connection, vector, strategy, ("SET LOCAL hnsw.ef_search = 100",))
        exact = [dense_ids(deps.connection, vector, strategy, EXACT_SETTINGS) for vector in vectors]
        entry: dict[str, Any] = {"exact": summarize([ms for _, ms in exact])}
        for ef_search in HNSW_EF_SEARCH_VALUES:
            settings = (f"SET LOCAL hnsw.ef_search = {ef_search}", "SET LOCAL hnsw.iterative_scan = strict_order")
            uses_index = plan_uses_hnsw(deps.connection, vectors[0], strategy, settings)
            indexed = [dense_ids(deps.connection, vector, strategy, settings) for vector in vectors]
            recalls = [len(set(a) & set(b)) / 10.0 for (a, _), (b, _) in zip(indexed, exact, strict=True)]
            on_topic = [r for r, flag in zip(recalls, answerable, strict=True) if flag]
            off_topic = [r for r, flag in zip(recalls, answerable, strict=True) if not flag]
            entry[f"hnsw_ef_search_{ef_search}"] = {
                "planner_uses_the_index": uses_index,
                "recall_at_10": round(sum(recalls) / len(recalls), 4),
                "recall_at_10_answerable": round(sum(on_topic) / len(on_topic), 4) if on_topic else None,
                "recall_at_10_unanswerable": round(sum(off_topic) / len(off_topic), 4) if off_topic else None,
                "queries_with_full_recall": sum(1 for r in recalls if r == 1.0),
                **summarize([ms for _, ms in indexed]),
            }
        report["strategies"][strategy] = entry
    return report


def hnsw_end_to_end(deps: Deps, test: list[Question], evalset: EvalSet, retrieval: dict[str, Any]) -> dict[str, Any]:
    """Does the approximate index change the retrieval metrics? The same test questions through an exact scan."""
    answerable = [question for question in test if question.answerable]
    rows = []
    exact_scores: dict[str, Scores] = {}
    for combination in (
        ("page_window", "dense", False),
        ("page_window", "hybrid", True),
        ("section", "dense", False),
        FULL,
    ):
        key = config_key(*combination)
        traces = run_retrieval(deps, answerable, config_for(deps, *combination, exact=True))
        exact = score(answerable, traces, evalset.gold)
        exact_scores[key] = exact
        indexed_ranks = retrieval["ranks"][key]
        summary = exact.summary()
        indexed = retrieval["configs"][key]["overall"]
        rows.append(
            {
                "config": key,
                "questions": len(answerable),
                "hit_at_1_index": indexed["hit_at_1"],
                "hit_at_1_exact": summary["hit_at_1"],
                "hit_at_5_index": indexed["hit_at_5"],
                "hit_at_5_exact": summary["hit_at_5"],
                "hit_at_5_exact_ci95": summary["hit_at_5_ci95"],
                "mrr_at_10_index": indexed["mrr_at_10"],
                "mrr_at_10_exact": summary["mrr_at_10"],
                "questions_whose_rank_differs": sum(
                    1 for qid, rank in zip(exact.ids, exact.ranks, strict=True) if indexed_ranks[qid] != rank
                ),
            }
        )
    comparisons = []
    for name, a, b in (
        ("chunking, dense only, exact scan", ("page_window", "dense", False), ("section", "dense", False)),
        ("chunking, hybrid + rerank, exact scan", ("page_window", "hybrid", True), FULL),
    ):
        comparisons.append(
            {
                "name": name,
                "a": config_key(*a),
                "b": config_key(*b),
                **compare(exact_scores[config_key(*a)], exact_scores[config_key(*b)]),
            }
        )
    return {"rows": rows, "comparisons": comparisons}


# --- the run ---------------------------------------------------------------------------


def machine_report(connection: Connection) -> dict[str, Any]:
    def run(*command: str) -> str:
        binary = shutil.which(command[0])
        if binary is None:
            return "not found"
        done = subprocess.run([binary, *command[1:]], capture_output=True, text=True, check=False)  # noqa: S603
        return (done.stdout + done.stderr).strip()

    llama = run("llama-server", "--version")
    versions = connection.execute(
        "SELECT current_setting('server_version'), (SELECT extversion FROM pg_extension WHERE extname = 'vector')"
    ).fetchone()
    connection.rollback()
    assert versions is not None
    return {
        "cpu": run("sysctl", "-n", "machdep.cpu.brand_string"),
        "memory_gb": round(int(run("sysctl", "-n", "hw.memsize") or 0) / 2**30),
        "os": f"{platform.system()} {platform.release()} {platform.machine()}",
        "llama_server": next((line for line in llama.splitlines() if line.startswith("version")), llama[:80]),
        "postgresql": str(versions[0]),
        "pgvector": str(versions[1]),
        "python": platform.python_version(),
    }


DETERMINISTIC_PARTS = ("retrieval", "abstention_signals")


def compare_with_previous(result: dict[str, Any], path: Path) -> dict[str, Any] | None:
    """How this run differs from the eval.json it is about to replace, when the two are comparable.

    Comparable means: same settings, same PDFs, same questions. Retrieval ranks and
    abstention signals are compared exactly, answers as text.
    """
    if not path.exists():
        return None
    previous = json.loads(path.read_text(encoding="utf-8"))
    current = json.loads(json.dumps(result))
    same_inputs = (
        previous.get("settings") == current["settings"]
        and previous.get("questions") == current["questions"]
        and [d["sha256"] for d in previous.get("corpus", {}).get("documents", [])]
        == [d["sha256"] for d in current["corpus"]["documents"]]
    )
    if not same_inputs or "answer_rows" not in previous:
        return None
    compared = identical = 0
    for name, rows in current["answer_rows"].items():
        before = {row["id"]: row["answer"] for row in previous["answer_rows"].get(name, [])}
        for row in rows:
            if row["id"] in before:
                compared += 1
                identical += before[row["id"]] == row["answer"]
    return {
        "previous_generated": previous.get("generated"),
        "retrieval_identical": previous["retrieval"] == current["retrieval"],
        "signals_identical": previous["abstention_signals"] == current["abstention_signals"],
        "answers_compared": compared,
        "answers_identical": identical,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--retrieval-only", action="store_true", help="skip answers, latency and the index comparison")
    parser.add_argument("--compare", type=Path, help="compare the retrieval numbers with a previous eval.json")
    arguments = parser.parse_args()

    settings = load_settings()
    tuned = load_tuned()
    if not tuned.tuned:
        raise SystemExit("config/retrieval.json holds placeholders. Run `make tune` first.")
    evalset = load_eval_set(settings)
    test = evalset.split("test")
    if evalset.skipped:
        print(
            f"eval: {len(evalset.skipped)} question(s) skipped because an evidence quote is not in this download "
            f"of the PDFs: {', '.join(evalset.skipped)}"
        )
    started = time.perf_counter()
    with connect(settings.database_url) as connection:
        deps = Deps(
            connection=connection,
            embedder=CachingEmbedder(LlamaEmbedder(settings.embed_url)),
            reranker=CachingReranker(LlamaReranker(settings.rerank_url)),
            answer_model=LlamaAnswerModel(settings.chat_url),
            tuned=tuned,
            titles=load_titles(connection),
        )
        if not deps.titles:
            raise SystemExit("the database has no documents. Run `make ingest` first.")
        retrieval, traces = evaluate_retrieval(deps, test, evalset)
        signals = {
            key: {
                question.id: best_signal(
                    traces[key][question.id].ranked, signal_name(key.split("/")[1], key.endswith("/rerank"))
                )
                for question in test
            }
            for key in (config_key(*BASELINE), config_key(*FULL))
        }
        result: dict[str, Any] = {
            "generated": datetime.datetime.now(datetime.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "split": "test",
            "machine": machine_report(connection),
            "snapshot_matches_manifest": evalset.snapshot_matches,
            "skipped_questions": evalset.skipped,
            "settings": tuned.as_dict(),
            "questions": {
                "test": len(test),
                "answerable": sum(1 for q in test if q.answerable),
                "unanswerable": sum(1 for q in test if not q.answerable),
                "by_kind": {
                    kind: sum(1 for q in test if q.kind == kind) for kind in (*ANSWERABLE_KINDS, "unanswerable")
                },
            },
            "corpus": corpus_report(connection),
            "retrieval": retrieval,
            "abstention_signals": signals,
        }
        if arguments.compare is not None:
            previous = json.loads(arguments.compare.read_text(encoding="utf-8"))
            same = all(previous.get(part) == json.loads(json.dumps(result[part])) for part in DETERMINISTIC_PARTS)
            print(
                "eval: retrieval ranks, metrics and abstention signals are IDENTICAL to " + str(arguments.compare)
                if same
                else "eval: retrieval numbers DIFFER from " + str(arguments.compare)
            )
            if not same:
                raise SystemExit(1)
        if arguments.retrieval_only:
            print(f"eval: retrieval only, nothing written ({time.perf_counter() - started:.0f} s)")
            return

        result["abstention"] = {}
        result["answers"] = {}
        result["answer_rows"] = {}
        generate_ms: list[float] = []
        for name, combination in (("full", FULL), ("baseline", BASELINE)):
            key = config_key(*combination)
            abstention, answers, timings, rows = evaluate_answers(
                deps, test, evalset, traces[key], key, retrieval["ranks"][key]
            )
            result["abstention"][name] = abstention
            result["answers"][name] = answers
            result["answer_rows"][name] = rows
            if name == "full":
                generate_ms = timings
            overall = answers["overall"]
            print(
                f"eval: answers {name:<8} contains the expected fact {overall['share_contains_expected_fact']:.3f}, "
                f"cited a covering excerpt {overall['share_cited_covering_excerpt']:.3f}, "
                "unanswerable refused before the model "
                f"{abstention['unanswerable']['share_refused_before_the_model']:.3f}"
            )
        result["latency"] = evaluate_latency(settings, deps, test, generate_ms)
        result["ingest"] = ingest_report(connection)
        result["hnsw"] = evaluate_hnsw(deps, evalset.questions)
        result["hnsw"]["end_to_end"] = hnsw_end_to_end(deps, test, evalset, retrieval)
    tuning_path = settings.root / "results" / "tuning.json"
    result["tuning"] = json.loads(tuning_path.read_text(encoding="utf-8")) if tuning_path.exists() else None
    result["seconds"] = round(time.perf_counter() - started, 1)

    results_dir = settings.root / "results"
    results_dir.mkdir(exist_ok=True)
    result["repeat"] = compare_with_previous(result, results_dir / "eval.json")
    if result["repeat"] is not None:
        repeat = result["repeat"]
        print(
            f"eval: against the previous results/eval.json ({repeat['previous_generated']}): retrieval ranks "
            f"{'identical' if repeat['retrieval_identical'] else 'DIFFERENT'}, abstention signals "
            f"{'identical' if repeat['signals_identical'] else 'DIFFERENT'}, "
            f"{repeat['answers_identical']} of {repeat['answers_compared']} answers identical"
        )
    (results_dir / "eval.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    write_eval_report(result, results_dir / "eval.md")
    full = retrieval["configs"][config_key(*FULL)]["overall"]
    base = retrieval["configs"][config_key(*BASELINE)]["overall"]
    print(
        f"eval: wrote results/eval.json and results/eval.md in {result['seconds']:.0f} s. "
        f"hit@5 on {retrieval['questions']} answerable test questions: baseline {base['hit_at_5']:.3f}, "
        f"full configuration {full['hit_at_5']:.3f}"
    )


if __name__ == "__main__":
    main()
