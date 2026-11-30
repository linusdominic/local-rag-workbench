"""Render results/tuning.json and results/eval.json as Markdown.

The numbers are the ones in the JSON files. The one table worked out here is the dev
trade-off of the abstention cut-off, which re-applies the cut-off rule to the dev scores
stored in tuning.json at several caps.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from ragbench.abstain import choose_cutoff, refused

TRADE_OFF_CONFIGS = ("page_window/dense/no-rerank", "section/hybrid/rerank")
TRADE_OFF_CAPS = (0.0, 0.05, 0.10, 0.20, 0.30, 0.50)

KIND_LABELS = {
    "exact_term": "exact term",
    "paraphrase": "paraphrase",
    "multi_section": "multi-section",
    "cross_lingual": "cross-lingual",
}


def table(headers: list[str], rows: list[list[Any]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "| " + " | ".join("---" for _ in headers) + " |"]
    lines.extend("| " + " | ".join(str(cell) for cell in row) + " |" for row in rows)
    return "\n".join(lines)


def pct(value: float) -> str:
    return f"{100 * value:.1f}%"


def num(value: float) -> str:
    return f"{value:.3f}"


def interval(pair: list[float], percent: bool = True) -> str:
    if percent:
        return f"{100 * pair[0]:.1f} to {100 * pair[1]:.1f}"
    return f"{pair[0]:+.3f} to {pair[1]:+.3f}"


def mark(chosen: bool) -> str:
    return "chosen" if chosen else ""


def config_label(key: str) -> str:
    chunking, search, rerank = key.split("/")
    return f"{chunking}, {search}" + (", rerank" if rerank == "rerank" else "")


# --- tuning ---------------------------------------------------------------------------


def write_tuning_report(result: dict[str, Any], path: Path) -> None:
    chosen = result["chosen"]
    questions = result["questions"]
    parts = [
        "# Settings chosen on the dev split",
        "",
        "Written by `make tune`. Every number here is from the dev split "
        f"({questions['dev']} questions: {questions['dev_answerable']} answerable, "
        f"{questions['dev_unanswerable']} unanswerable). The test split is not touched by this command.",
        "",
        f"Chosen: section chunks of {chosen['section_target_tokens']} tokens, {chosen['candidates']} candidates (N), "
        f"{chosen['final_k']} excerpts in the prompt (K), fusion constant {chosen['rrf_k']}.",
        "",
        "## Section chunk size",
        "",
        f"Rule: {result['section_size']['rule']}.",
        "",
        table(
            [
                "target tokens",
                "chunks",
                "mean tokens",
                "hybrid + rerank hit@5",
                "hybrid + rerank MRR@10",
                "dense hit@5",
                "dense MRR@10",
                "",
            ],
            [
                [
                    row["target_tokens"],
                    f"{row['chunks']:,}",
                    row["mean_tokens"],
                    pct(row["hybrid_rerank"]["hit_at_5"]),
                    num(row["hybrid_rerank"]["mrr_at_10"]),
                    pct(row["dense"]["hit_at_5"]),
                    num(row["dense"]["mrr_at_10"]),
                    mark(row["target_tokens"] == chosen["section_target_tokens"]),
                ]
                for row in result["section_size"]["rows"]
            ],
        ),
        "",
        "A larger chunk covers an evidence quote more easily, so hit@k favours larger chunks by construction. "
        "The mean size is shown so that the gain can be weighed against it.",
        "",
        "## Fusion constant",
        "",
        f"Rule: {result['rrf_k']['rule']}.",
        "",
        table(
            ["k", "hit@1", "hit@5", "MRR@10", ""],
            [
                [
                    row["rrf_k"],
                    pct(row["hit_at_1"]),
                    pct(row["hit_at_5"]),
                    num(row["mrr_at_10"]),
                    mark(row["rrf_k"] == chosen["rrf_k"]),
                ]
                for row in result["rrf_k"]["rows"]
            ],
        ),
        "",
        "## Candidates passed to the reranker (N)",
        "",
        f"Rule: {result['candidates']['rule']}.",
        "",
        table(
            ["N", "hit@1", "hit@5", "MRR@10", ""],
            [
                [
                    row["candidates"],
                    pct(row["hit_at_1"]),
                    pct(row["hit_at_5"]),
                    num(row["mrr_at_10"]),
                    mark(row["candidates"] == chosen["candidates"]),
                ]
                for row in result["candidates"]["rows"]
            ],
        ),
        "",
        "## Excerpts in the prompt (K)",
        "",
        f"Rule: {result['final_k']['rule']}. The answer model was called for every answerable dev question.",
        "",
        table(
            [
                "K",
                "contains the expected fact",
                "refused by the model",
                "flagged by the checks",
                "mean prompt tokens",
                "mean seconds per answer",
                "",
            ],
            [
                [
                    row["final_k"],
                    pct(row["contains_expected_fact"]),
                    pct(row["refused_by_model"]),
                    pct(row["flagged"]),
                    f"{row['mean_prompt_tokens']:,}",
                    row["mean_generate_seconds"],
                    mark(row["final_k"] == chosen["final_k"]),
                ]
                for row in result["final_k"]["rows"]
            ],
        ),
        "",
        "## Abstention cut-offs",
        "",
        f"Rule: {result['cutoffs']['rule']}. One cut-off per configuration, on that configuration's own signal.",
        "",
        table(
            [
                "configuration",
                "signal",
                "cut-off",
                "unanswerable refused",
                "answerable wrongly refused",
                "balanced rule: cut-off",
                "balanced rule: unanswerable refused",
                "balanced rule: answerable wrongly refused",
            ],
            [
                [
                    config_label(row["config"]),
                    row["signal"],
                    f"{row['cutoff']:.4f}",
                    f"{row['unanswerable_refused']} of {row['unanswerable']}",
                    f"{row['answerable_wrongly_refused']} of {row['answerable']}",
                    f"{row['balanced_rule']['cutoff']:.4f}",
                    f"{row['balanced_rule']['unanswerable_refused']} of {row['unanswerable']}",
                    f"{row['balanced_rule']['answerable_wrongly_refused']} of {row['answerable']}",
                ]
                for row in result["cutoffs"]["rows"]
            ],
        ),
        "",
        "The balanced rule maximises the share of unanswerable questions refused plus the share of answerable "
        "questions kept. It was the first rule tried and is not used: to catch near-miss questions, whose passages "
        "score as high as those of answerable questions, it refuses a large share of the answerable ones.",
        "",
        f"With {questions['dev_unanswerable']} unanswerable dev questions each cut-off is a coarse estimate. "
        "The test split shows how well it carries over.",
        "",
        "### The trade-off behind the cap",
        "",
        "The same rule at other caps, on the dev scores of two configurations. A higher cap refuses more "
        "unanswerable questions and more answerable ones.",
        "",
    ]
    for row in result["cutoffs"]["rows"]:
        if row["config"] not in TRADE_OFF_CONFIGS:
            continue
        good = row["dev_scores"]["answerable"]
        bad = row["dev_scores"]["unanswerable"]
        trade_rows = []
        for cap in TRADE_OFF_CAPS:
            cutoff = choose_cutoff(good, bad, cap)
            trade_rows.append(
                [
                    f"{cap:.0%}",
                    f"{cutoff:.4f}",
                    f"{refused(bad, cutoff)} of {len(bad)}",
                    f"{refused(good, cutoff)} of {len(good)}",
                ]
            )
        parts += [
            f"{config_label(row['config'])} (signal: best {row['signal']} score)",
            "",
            table(
                ["cap on wrong refusals", "cut-off", "unanswerable refused", "answerable wrongly refused"], trade_rows
            ),
            "",
        ]
    path.write_text("\n".join(parts), encoding="utf-8")


# --- evaluation -----------------------------------------------------------------------


def _verdict(comparison: dict[str, Any]) -> str:
    difference = comparison["hit_at_5_difference"]
    if not comparison["significant"]:
        return "not significant"
    return "b better" if difference > 0 else "a better"


def _outcome_row(label: str, block: dict[str, Any]) -> list[Any]:
    return [
        label,
        block["questions"],
        f"{block['refused_before_the_model']} ({pct(block['share_refused_before_the_model'])})",
        f"{block['refused_by_the_model']} ({pct(block['share_refused_by_the_model'])})",
        f"{block['answered']} ({pct(block['share_answered'])})",
        f"{block['model_alone_refused']} ({pct(block['share_model_alone_refused'])})",
    ]


def write_eval_report(result: dict[str, Any], path: Path) -> None:
    machine = result["machine"]
    settings = result["settings"]
    questions = result["questions"]
    retrieval = result["retrieval"]
    configs = retrieval["configs"]
    kinds = [kind for kind in KIND_LABELS if kind in next(iter(configs.values()))["by_kind"]]
    parts: list[str] = [
        "# Evaluation results",
        "",
        f"Written by `make eval` on {result['generated']}. Machine: {machine['cpu']}, {machine['memory_gb']} GB, "
        f"{machine['os']}; llama-server {machine['llama_server'].removeprefix('version: ')}; "
        f"PostgreSQL {machine['postgresql']} with pgvector {machine['pgvector']}.",
        "",
        f"Everything below is measured on the test split: {questions['test']} questions, {questions['answerable']} "
        f"answerable ("
        + ", ".join(f"{questions['by_kind'][kind]} {KIND_LABELS[kind]}" for kind in kinds)
        + f") and {questions['unanswerable']} unanswerable.",
        "",
        f"Settings, chosen on the dev split (see [tuning.md](tuning.md)): section chunks of "
        f"{settings['section_target_tokens']} tokens, {settings['candidates']} candidates (N), {settings['final_k']} "
        f"excerpts in the prompt (K), fusion constant {settings['rrf_k']}.",
        "",
    ]
    if not result["snapshot_matches_manifest"]:
        parts += [
            "The PDFs in corpus/ are not the snapshot recorded in manifests/corpus.json. "
            f"{len(result['skipped_questions'])} question(s) were skipped because their evidence quote is no longer "
            "in the text.",
            "",
        ]
    corpus = result["corpus"]
    parts += [
        "## Corpus",
        "",
        table(
            ["document", "pages", "characters", "sections"],
            [[d["title"], f"{d['pages']:,}", f"{d['chars']:,}", f"{d['sections']:,}"] for d in corpus["documents"]],
        ),
        "",
        table(
            ["chunking", "chunks", "mean tokens", "median tokens", "95th percentile", "largest"],
            [
                [name, f"{c['chunks']:,}", c["mean_tokens"], c["median_tokens"], c["p95_tokens"], c["max_tokens"]]
                for name, c in corpus["chunks"].items()
            ],
        ),
        "",
        "## 1. Retrieval",
        "",
        f"{retrieval['questions']} answerable test questions. A question is a hit at k when a chunk in the top k "
        "covers its evidence quote (both quotes for a multi-section question). The interval is a 95% percentile "
        "bootstrap over questions.",
        "",
        table(
            ["chunking, search", "hit@1", "hit@5", "95% interval for hit@5", "MRR@10"],
            [
                [
                    config_label(key),
                    pct(block["overall"]["hit_at_1"]),
                    pct(block["overall"]["hit_at_5"]),
                    interval(block["overall"]["hit_at_5_ci95"]),
                    num(block["overall"]["mrr_at_10"]),
                ]
                for key, block in configs.items()
            ],
        ),
        "",
        "### hit@5 by kind of question",
        "",
        table(
            [
                "chunking, search",
                *[f"{KIND_LABELS[k]} ({next(iter(configs.values()))['by_kind'][k]['questions']})" for k in kinds],
            ],
            [
                [config_label(key), *[pct(block["by_kind"][k]["hit_at_5"]) for k in kinds]]
                for key, block in configs.items()
            ],
        ),
        "",
        "### MRR@10 by kind of question",
        "",
        table(
            ["chunking, search", *[KIND_LABELS[k] for k in kinds]],
            [
                [config_label(key), *[num(block["by_kind"][k]["mrr_at_10"]) for k in kinds]]
                for key, block in configs.items()
            ],
        ),
        "",
        "### Paired comparisons",
        "",
        "Each row compares configuration b with configuration a on the same questions. The p-value is an exact "
        "McNemar test on hit@5 (only the questions that one configuration got and the other missed count). "
        "A difference is called significant below 0.05. The MRR@10 interval is a paired bootstrap; "
        "it excludes zero when marked with *.",
        "",
        table(
            [
                "comparison",
                "a",
                "b",
                "questions",
                "hit@5 a",
                "hit@5 b",
                "only a hit",
                "only b hit",
                "p",
                "hit@5",
                "MRR@10 b minus a (95% interval)",
            ],
            [
                [
                    c["name"],
                    config_label(c["a"]),
                    config_label(c["b"]),
                    c["questions"],
                    pct(c["hit_at_5_a"]),
                    pct(c["hit_at_5_b"]),
                    c["only_a_hit"],
                    c["only_b_hit"],
                    f"{c['mcnemar_p']:.3f}",
                    _verdict(c),
                    f"{c['mrr_at_10_difference']:+.3f} ({interval(c['mrr_at_10_difference_ci95'], percent=False)})"
                    + ("*" if c["mrr_significant"] else ""),
                ]
                for c in retrieval["comparisons"]
            ],
        ),
        "",
    ]
    if "abstention" not in result:
        path.write_text("\n".join(parts), encoding="utf-8")
        return

    parts += [
        "## 2. Abstention",
        "",
        "The rule refuses in code, before the answer model is called, when the best retrieval score is below the "
        "cut-off chosen on the dev split. To count the two layers separately the model was also called for the "
        'questions the rule refused. "Model alone" is how many it would have refused with no rule at all.',
        "",
    ]
    for name, title in (("full", "Full configuration"), ("baseline", "Baseline")):
        block = result["abstention"][name]
        parts += [
            f"### {title}: {config_label(block['config'])}",
            "",
            f"Signal: best {block['signal']} score. Cut-off: {block['cutoff']:.4f}.",
            "",
            table(
                [
                    "questions",
                    "n",
                    "refused before the model",
                    "refused by the model",
                    "answered",
                    "model alone would refuse",
                ],
                [
                    _outcome_row("unanswerable, all", block["unanswerable"]),
                    _outcome_row("unanswerable, plainly outside", block["unanswerable_outside"]),
                    _outcome_row("unanswerable, near miss", block["unanswerable_near_miss"]),
                    _outcome_row("answerable (a refusal here is wrong)", block["answerable"]),
                ],
            ),
            "",
            f"Of the {block['answerable']['refused_before_the_model']} answerable questions the rule refused, "
            f"{block['answerable_refused_with_evidence_in_prompt']} had their evidence among the "
            f"{result['settings']['final_k']} excerpts the model would have been given.",
            "",
        ]
    parts += [
        "## 3. Answers",
        "",
        "Answerable test questions, through the whole pipeline including the abstention rule. "
        '"Contains the expected fact" means the answer matches every `must_include` pattern of the question. '
        'It is a string check, not a judgement of correctness. "Cited a covering excerpt" means a citation in the '
        "answer points at an excerpt whose span covers the evidence quote. Shares are of all answerable questions.",
        "",
    ]
    answer_rows = []
    for name, title in (("full", "full"), ("baseline", "baseline")):
        block = result["answers"][name]["overall"]
        answer_rows.append(
            [
                f"{title}: {config_label(result['answers'][name]['config'])}",
                block["questions"],
                block["answered"],
                f"{block['contains_expected_fact']} ({pct(block['share_contains_expected_fact'])})",
                f"{block['cited_covering_excerpt']} ({pct(block['share_cited_covering_excerpt'])})",
                f"{block['fact_and_covering_citation']} ({pct(block['share_fact_and_covering_citation'])})",
                f"{block['flagged_by_checks']} ({pct(block['share_flagged_by_checks'])})",
                pct(block["share_contains_expected_fact_without_the_rule"]),
            ]
        )
    parts += [
        table(
            [
                "configuration",
                "questions",
                "answered",
                "contains the expected fact",
                "cited a covering excerpt",
                "both",
                "flagged by the checks",
                "expected fact if the rule never refused",
            ],
            answer_rows,
        ),
        "",
        *[
            f"{title.capitalize()}: {block['fact_without_covering_citation']} delivered answers contain the expected "
            f"fact without citing a covering excerpt; for "
            f"{block['fact_without_covering_citation_but_evidence_in_prompt']} of them the evidence was among the "
            "excerpts and the model cited a different one. Flags among delivered answers: "
            + (
                ", ".join(f"{name.replace('_', ' ')} {count}" for name, count in block["flag_reasons"].items())
                or "none"
            )
            + "."
            for title, block in (
                ("full", result["answers"]["full"]["overall"]),
                ("baseline", result["answers"]["baseline"]["overall"]),
            )
        ],
        "",
        "### Contains the expected fact, by kind",
        "",
        table(
            ["configuration", *[KIND_LABELS[k] for k in kinds]],
            [
                [
                    name,
                    *[
                        f"{result['answers'][name]['by_kind'][k]['contains_expected_fact']} of "
                        f"{result['answers'][name]['by_kind'][k]['questions']}"
                        for k in kinds
                    ],
                ]
                for name in ("full", "baseline")
            ],
        ),
        "",
    ]

    latency = result["latency"]
    stage_names = {
        "embed": "embed the question",
        "dense": "dense list (inside the statement)",
        "keyword": "keyword list (inside the statement)",
        "fuse": "fuse (inside the statement)",
        "search_statement": "the hybrid statement, wall clock",
        "rerank": f"rerank {latency['candidates_reranked']} candidates",
        "generate": "generate the answer",
    }
    parts += [
        "## 4. Latency and ingest",
        "",
        f"Full configuration ({config_label(latency['config'])}), one pass over the {latency['questions']} test "
        f"questions with nothing cached. The reranker reads {latency['mean_tokens_reranked']:,} tokens of excerpts per "
        "question on average.",
        "",
        table(
            ["stage", "p50 ms", "p95 ms", "n"],
            [
                [stage_names[name], f"{block['p50_ms']:,.1f}", f"{block['p95_ms']:,.1f}", block["n"]]
                for name, block in latency["stages"].items()
                if block.get("n")
            ],
        ),
        "",
        latency["note"],
        "",
    ]
    if result["ingest"]:
        parts += [
            table(
                [
                    "chunking",
                    "pages",
                    "chunks embedded",
                    "tokens embedded",
                    "chunking seconds",
                    "embedding seconds",
                    "chunks per second",
                    "tokens per second",
                ],
                [
                    [
                        name,
                        f"{block['pages']:,}",
                        f"{block['chunks_embedded']:,}",
                        f"{block['tokens_embedded']:,}",
                        block["chunk_seconds"],
                        block["embed_seconds"],
                        block["chunks_per_second"],
                        f"{block['tokens_per_second']:,}" if block["tokens_per_second"] else "",
                    ]
                    for name, block in result["ingest"].items()
                ],
            ),
            "",
            "Ingest times are the ones `make ingest` recorded when it embedded the chunks.",
            "",
        ]
    hnsw = result["hnsw"]
    hnsw_rows = []
    for strategy, block in hnsw["strategies"].items():
        exact = block["exact"]
        hnsw_rows.append(
            [strategy, "exact scan", "100.0%", "100.0%", "100.0%", f"{exact['p50_ms']:.1f}", f"{exact['p95_ms']:.1f}"]
        )
        for name, entry in block.items():
            if not name.startswith("hnsw_ef_search_"):
                continue
            path_label = "HNSW" if entry["planner_uses_the_index"] else "the planner chooses a sequential scan"
            hnsw_rows.append(
                [
                    strategy,
                    f"{path_label}, ef_search = {name.removeprefix('hnsw_ef_search_')}",
                    pct(entry["recall_at_10"]),
                    pct(entry["recall_at_10_answerable"]) if entry["recall_at_10_answerable"] is not None else "",
                    pct(entry["recall_at_10_unanswerable"]) if entry["recall_at_10_unanswerable"] is not None else "",
                    f"{entry['p50_ms']:.1f}",
                    f"{entry['p95_ms']:.1f}",
                ]
            )
    parts += [
        "## 5. HNSW index against an exact scan",
        "",
        f"Top 10 by cosine distance for all {hnsw['questions']} evaluation questions ({hnsw['answerable']} answerable, "
        f"{hnsw['unanswerable']} unanswerable; no labels are involved, so both splits are used). Recall@10 is the "
        "share of the exact top 10 that the index returned. The system runs with ef_search = 100.",
        "",
        table(
            [
                "chunking",
                "access path",
                "recall@10",
                "recall@10, answerable questions",
                "recall@10, unanswerable questions",
                "p50 ms",
                "p95 ms",
            ],
            hnsw_rows,
        ),
        "",
    ]
    if hnsw.get("end_to_end"):
        end_to_end = hnsw["end_to_end"]
        parts += [
            "What the approximation costs downstream: the answerable test questions again, with an exact scan in "
            "place of the index for the dense list.",
            "",
            table(
                [
                    "configuration",
                    "hit@1, index",
                    "hit@1, exact",
                    "hit@5, index",
                    "hit@5, exact",
                    "MRR@10, index",
                    "MRR@10, exact",
                    "questions whose evidence rank differs",
                ],
                [
                    [
                        config_label(row["config"]),
                        pct(row["hit_at_1_index"]),
                        pct(row["hit_at_1_exact"]),
                        pct(row["hit_at_5_index"]),
                        pct(row["hit_at_5_exact"]),
                        num(row["mrr_at_10_index"]),
                        num(row["mrr_at_10_exact"]),
                        f"{row['questions_whose_rank_differs']} of {row['questions']}",
                    ]
                    for row in end_to_end["rows"]
                ],
            ),
            "",
            "The chunking comparison again, with exact scans on both sides:",
            "",
            table(
                [
                    "comparison",
                    "a",
                    "b",
                    "hit@5 a",
                    "hit@5 b",
                    "only a hit",
                    "only b hit",
                    "p",
                    "hit@5",
                    "MRR@10 b minus a (95% interval)",
                ],
                [
                    [
                        c["name"],
                        config_label(c["a"]),
                        config_label(c["b"]),
                        pct(c["hit_at_5_a"]),
                        pct(c["hit_at_5_b"]),
                        c["only_a_hit"],
                        c["only_b_hit"],
                        f"{c['mcnemar_p']:.3f}",
                        _verdict(c),
                        f"{c['mrr_at_10_difference']:+.3f} ({interval(c['mrr_at_10_difference_ci95'], percent=False)})"
                        + ("*" if c["mrr_significant"] else ""),
                    ]
                    for c in end_to_end["comparisons"]
                ],
            ),
            "",
        ]
    repeat = result.get("repeat")
    if repeat:
        parts += [
            "## Repeatability",
            "",
            f"This run replaced a `results/eval.json` written on {repeat['previous_generated']} with the same "
            "settings, the same PDFs and the same questions. Compared with that run: the rank of the evidence for "
            "every question in every configuration is "
            + ("identical" if repeat["retrieval_identical"] else "NOT identical")
            + ", the abstention scores are "
            + ("identical" if repeat["signals_identical"] else "NOT identical")
            + f", and {repeat['answers_identical']} of {repeat['answers_compared']} answers are the same text.",
            "",
        ]
    path.write_text("\n".join(parts), encoding="utf-8")


def main() -> None:
    """Render the Markdown reports again from the JSON files in results/."""
    import json

    from ragbench.config import ROOT

    results = ROOT / "results"
    for name, writer in (("tuning", write_tuning_report), ("eval", write_eval_report)):
        source = results / f"{name}.json"
        if source.exists():
            writer(json.loads(source.read_text(encoding="utf-8")), results / f"{name}.md")
            print(f"wrote results/{name}.md")


if __name__ == "__main__":
    main()
