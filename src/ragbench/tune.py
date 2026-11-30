"""Choose the retrieval settings on the DEV split, and only on the dev split.

    python -m ragbench.tune

Five choices, each by a rule fixed before the numbers were seen:

1. Section chunk size, from 256, 384 and 512 tokens: the best hit@5, then MRR@10, of
   hybrid search with reranking (30 candidates, fusion constant 60); ties go to the
   smaller size.
2. Fusion constant, from 10, 30, 60 and 100: the best MRR@10, then hit@5, of hybrid search
   without reranking; ties go to the value closest to 60.
3. Candidate count N, from 10, 20, 30 and 50: the best hit@5, then MRR@10, of hybrid
   search with reranking; ties go to the smaller N, which reranks faster.
4. Excerpts in the prompt K, from 3, 5 and 8: the highest share of answers that contain
   the expected fact; ties go to the smaller K.
5. One abstention cut-off per configuration: among the values that wrongly refuse at
   most 5% of the answerable dev questions, the one that refuses the most unanswerable
   questions. (The rule first tried, a balanced one, is reported next to it. See
   abstain.py for why it was replaced, on the dev split, before the test split was run.)

Writes config/retrieval.json (the chosen values, read by everything else) and
results/tuning.json and results/tuning.md (the dev numbers behind each choice).
The test split is never loaded into a retrieval call here.
"""

from __future__ import annotations

import json
import time
from typing import Any

import psycopg

from ragbench.abstain import MAX_WRONG_REFUSAL_SHARE, balanced_cutoff, choose_cutoff, refused, signal_name
from ragbench.config import load_settings
from ragbench.db import connect, migrate
from ragbench.evalcore import (
    CHUNKINGS,
    SEARCHES,
    CachingEmbedder,
    CachingReranker,
    EvalSet,
    Scores,
    config_for,
    load_eval_set,
    run_retrieval,
    score,
)
from ragbench.evalset import Question, contains_expected_fact
from ragbench.ingest import CachedCounter, ingest_document
from ragbench.models import LlamaAnswerModel, LlamaEmbedder, LlamaReranker
from ragbench.parse import corpus_documents, file_sha256, load_document
from ragbench.pipeline import Deps, answer, best_signal, load_titles
from ragbench.report import write_tuning_report
from ragbench.tuned import Tuned, config_key, save_tuned

SECTION_SIZES = (256, 384, 512)
RRF_CONSTANTS = (10, 30, 60, 100)
CANDIDATE_COUNTS = (10, 20, 30, 50)
FINAL_KS = (3, 5, 8)
START = Tuned(tuned=False, section_target_tokens=384, candidates=30, final_k=5, rrf_k=60, cutoffs={})

Connection = psycopg.Connection[tuple[object, ...]]


def ensure_variants(connection: Connection, embedder: LlamaEmbedder) -> None:
    """Ingest the three section sizes side by side (strategies section_256, section_384, section_512)."""
    settings = load_settings()
    counter = CachedCounter(embedder)
    for corpus_document in corpus_documents(settings):
        digest = file_sha256(settings.corpus_dir / corpus_document.file_name)
        parsed = load_document(settings, corpus_document, digest)
        for size in SECTION_SIZES:
            report = ingest_document(
                connection,
                parsed,
                corpus_document.file_name,
                digest,
                f"section_{size}",
                embedder,
                counter,
                section_target=size,
                progress=True,
            )
            if report.changed:
                print(f"tune: ingested {parsed.id} section_{size}: {report.chunks_embedded:,} chunks embedded")


def chunk_stats(connection: Connection, strategy: str) -> dict[str, float | int]:
    row = connection.execute(
        "SELECT count(*), avg(tokens), percentile_cont(0.5) WITHIN GROUP (ORDER BY tokens), max(tokens) "
        "FROM chunks WHERE strategy = %s",
        (strategy,),
    ).fetchone()
    connection.rollback()
    assert row is not None
    return {
        "chunks": int(str(row[0])),
        "mean_tokens": round(float(str(row[1])), 1),
        "median_tokens": round(float(str(row[2])), 1),
        "max_tokens": int(str(row[3])),
    }


def materialise_section(connection: Connection, size: int) -> int:
    """Make strategy 'section' hold exactly the chunks (and vectors) of the chosen size.

    The rows are copied from section_<size>, so nothing is embedded twice. `make ingest`
    afterwards finds every hash present and does nothing.
    """
    source = f"section_{size}"
    with connection.cursor() as cursor:
        cursor.execute(
            """
            DELETE FROM chunks old
            WHERE old.strategy = 'section'
              AND NOT EXISTS (
                  SELECT 1 FROM chunks new
                  WHERE new.strategy = %s AND new.document_id = old.document_id
                    AND new.content_hash = old.content_hash)
            """,
            (source,),
        )
        cursor.execute(
            """
            INSERT INTO chunks (document_id, strategy, ordinal, section_path, page_start, page_end, char_start,
                                char_end, header, body, tokens, content_hash, embedding)
            SELECT document_id, 'section', ordinal, section_path, page_start, page_end, char_start,
                   char_end, header, body, tokens, content_hash, embedding
            FROM chunks WHERE strategy = %s ORDER BY id
            ON CONFLICT (document_id, strategy, content_hash) DO NOTHING
            """,
            (source,),
        )
        copied = cursor.rowcount
        cursor.execute("ANALYZE chunks")
    connection.commit()
    return copied


def brief(scores: Scores) -> dict[str, Any]:
    summary = scores.summary()
    return {key: summary[key] for key in ("questions", "hit_at_1", "hit_at_5", "mrr_at_10")}


def tune_chunk_size(deps: Deps, dev: list[Question], evalset: EvalSet) -> tuple[int, list[dict[str, Any]]]:
    rows: list[dict[str, Any]] = []
    for size in SECTION_SIZES:
        strategy = f"section_{size}"
        dense = score(
            dev, run_retrieval(deps, dev, config_for(deps, strategy, "dense", False, exact=True)), evalset.gold
        )
        full = score(
            dev, run_retrieval(deps, dev, config_for(deps, strategy, "hybrid", True, exact=True)), evalset.gold
        )
        rows.append(
            {
                "target_tokens": size,
                **chunk_stats(deps.connection, strategy),
                "dense": brief(dense),
                "hybrid_rerank": brief(full),
            }
        )
        print(f"tune: section size {size}: hybrid+rerank {rows[-1]['hybrid_rerank']}, dense {rows[-1]['dense']}")
    best = max(
        rows,
        key=lambda r: (r["hybrid_rerank"]["hit_at_5"], r["hybrid_rerank"]["mrr_at_10"], -r["target_tokens"]),
    )
    return int(best["target_tokens"]), rows


def tune_rrf(deps: Deps, dev: list[Question], evalset: EvalSet) -> tuple[int, list[dict[str, Any]]]:
    rows = []
    for constant in RRF_CONSTANTS:
        scores = score(
            dev, run_retrieval(deps, dev, config_for(deps, "section", "hybrid", False, rrf_k=constant)), evalset.gold
        )
        rows.append({"rrf_k": constant, **brief(scores)})
        print(f"tune: fusion constant {constant}: {rows[-1]}")
    best = max(rows, key=lambda r: (r["mrr_at_10"], r["hit_at_5"], -abs(r["rrf_k"] - 60)))
    return int(best["rrf_k"]), rows


def tune_candidates(deps: Deps, dev: list[Question], evalset: EvalSet) -> tuple[int, list[dict[str, Any]]]:
    rows = []
    for count in CANDIDATE_COUNTS:
        config = config_for(deps, "section", "hybrid", True, candidates=count, final_k=min(count, deps.tuned.final_k))
        scores = score(dev, run_retrieval(deps, dev, config), evalset.gold)
        rows.append({"candidates": count, **brief(scores)})
        print(f"tune: candidates {count}: {rows[-1]}")
    best = max(rows, key=lambda r: (r["hit_at_5"], r["mrr_at_10"], -r["candidates"]))
    return int(best["candidates"]), rows


def tune_final_k(deps: Deps, dev: list[Question], evalset: EvalSet) -> tuple[int, list[dict[str, Any]]]:
    answerable = [question for question in dev if question.answerable]
    rows = []
    for final_k in FINAL_KS:
        config = config_for(deps, "section", "hybrid", True, final_k=final_k)
        traces = run_retrieval(deps, answerable, config)
        correct = refused = flagged = 0
        prompt_tokens = 0
        started = time.perf_counter()
        for question in answerable:
            result = answer(traces[question.id], deps, force_model=True)
            correct += contains_expected_fact(result.answer, question.must_include)
            refused += result.checks.refusal
            flagged += result.checks.flagged
            prompt_tokens += result.prompt_tokens
        seconds = time.perf_counter() - started
        rows.append(
            {
                "final_k": final_k,
                "questions": len(answerable),
                "contains_expected_fact": round(correct / len(answerable), 4),
                "refused_by_model": round(refused / len(answerable), 4),
                "flagged": round(flagged / len(answerable), 4),
                "mean_prompt_tokens": round(prompt_tokens / len(answerable)),
                "mean_generate_seconds": round(seconds / len(answerable), 2),
            }
        )
        print(f"tune: excerpts in the prompt {final_k}: {rows[-1]}")
    best = max(rows, key=lambda r: (r["contains_expected_fact"], -r["final_k"]))
    return int(best["final_k"]), rows


def tune_cutoffs(deps: Deps, dev: list[Question]) -> tuple[dict[str, float], list[dict[str, Any]]]:
    answerable = [question for question in dev if question.answerable]
    unanswerable = [question for question in dev if not question.answerable]
    cutoffs: dict[str, float] = {}
    rows = []
    for chunking in CHUNKINGS:
        for search in SEARCHES:
            for rerank in (False, True):
                config = config_for(deps, chunking, search, rerank)
                signal = signal_name(search, rerank)
                traces = run_retrieval(deps, dev, config)
                good = [best_signal(traces[q.id].ranked, signal) for q in answerable]
                bad = [best_signal(traces[q.id].ranked, signal) for q in unanswerable]
                cutoff = choose_cutoff(good, bad)
                balanced, _ = balanced_cutoff(good, bad)
                key = config_key(chunking, search, rerank)
                cutoffs[key] = round(cutoff, 6)
                rows.append(
                    {
                        "config": key,
                        "signal": signal,
                        "cutoff": round(cutoff, 6),
                        "unanswerable": len(bad),
                        "unanswerable_refused": refused(bad, cutoff),
                        "answerable": len(good),
                        "answerable_wrongly_refused": refused(good, cutoff),
                        "balanced_rule": {
                            "cutoff": round(balanced, 6),
                            "unanswerable_refused": refused(bad, balanced),
                            "answerable_wrongly_refused": refused(good, balanced),
                        },
                        "dev_scores": {
                            "answerable": [None if s is None else round(s, 4) for s in good],
                            "unanswerable": [None if s is None else round(s, 4) for s in bad],
                        },
                    }
                )
                print(f"tune: cut-off { {k: v for k, v in rows[-1].items() if k != 'dev_scores'} }")
    return cutoffs, rows


def main() -> None:
    settings = load_settings()
    evalset = load_eval_set(settings)
    dev = evalset.split("dev")
    started = time.perf_counter()
    embedder = LlamaEmbedder(settings.embed_url)
    with connect(settings.database_url) as connection:
        migrate(connection)
        ensure_variants(connection, embedder)
        deps = Deps(
            connection=connection,
            embedder=CachingEmbedder(embedder),
            reranker=CachingReranker(LlamaReranker(settings.rerank_url)),
            answer_model=LlamaAnswerModel(settings.chat_url),
            tuned=START,
            titles=load_titles(connection),
        )
        size, size_rows = tune_chunk_size(deps, dev, evalset)
        copied = materialise_section(connection, size)
        print(f"tune: chose section size {size}; strategy 'section' now holds it ({copied:,} rows copied)")
        deps.tuned = Tuned(True, size, START.candidates, START.final_k, START.rrf_k, {})

        rrf_k, rrf_rows = tune_rrf(deps, dev, evalset)
        deps.tuned = Tuned(True, size, START.candidates, START.final_k, rrf_k, {})
        candidates, candidate_rows = tune_candidates(deps, dev, evalset)
        deps.tuned = Tuned(True, size, candidates, min(START.final_k, candidates), rrf_k, {})
        final_k, final_k_rows = tune_final_k(deps, dev, evalset)
        deps.tuned = Tuned(True, size, candidates, final_k, rrf_k, {})
        cutoffs, cutoff_rows = tune_cutoffs(deps, dev)
        chosen = Tuned(True, size, candidates, final_k, rrf_k, cutoffs)

    save_tuned(chosen, "Chosen on the dev split by `make tune`. The dev numbers are in results/tuning.md.")
    result = {
        "split": "dev",
        "snapshot_matches_manifest": evalset.snapshot_matches,
        "questions": {
            "dev": len(dev),
            "dev_answerable": sum(1 for q in dev if q.answerable),
            "dev_unanswerable": sum(1 for q in dev if not q.answerable),
            "skipped": evalset.skipped,
        },
        "chosen": chosen.as_dict(),
        "section_size": {"rule": "hit@5, then MRR@10, of hybrid+rerank; ties to the smaller size", "rows": size_rows},
        "rrf_k": {
            "rule": "MRR@10, then hit@5, of hybrid without rerank; ties to the value closest to 60",
            "rows": rrf_rows,
        },
        "candidates": {"rule": "hit@5, then MRR@10, of hybrid+rerank; ties to the smaller N", "rows": candidate_rows},
        "final_k": {
            "rule": "share of answers that contain the expected fact; ties to the smaller K",
            "rows": final_k_rows,
        },
        "cutoffs": {
            "rule": (
                f"refuse the most unanswerable questions while wrongly refusing at most "
                f"{MAX_WRONG_REFUSAL_SHARE:.0%} of the answerable ones; ties to the lower cut-off"
            ),
            "rows": cutoff_rows,
        },
        "seconds": round(time.perf_counter() - started, 1),
    }
    results_dir = settings.root / "results"
    results_dir.mkdir(exist_ok=True)
    (results_dir / "tuning.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    write_tuning_report(result, results_dir / "tuning.md")
    print(f"tune: chose {json.dumps(chosen.as_dict())}")
    print(f"tune: wrote config/retrieval.json, results/tuning.json and results/tuning.md in {result['seconds']} s")


if __name__ == "__main__":
    main()
