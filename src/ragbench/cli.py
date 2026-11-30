"""Ask one question from the command line.

python -m ragbench.cli "How long can an AgentCore Runtime session run?"
python -m ragbench.cli --chunking page_window --search dense --no-rerank "..."
"""

from __future__ import annotations

import argparse
import textwrap

from ragbench.config import load_settings
from ragbench.db import connect
from ragbench.models import LlamaAnswerModel, LlamaEmbedder, LlamaReranker
from ragbench.pipeline import Deps, ask, default_config, load_titles, result_payload
from ragbench.retrieval import SEARCH_MODES
from ragbench.tuned import load_tuned


def _score(value: object, digits: int = 3) -> str:
    return "-" if value is None else f"{float(str(value)):.{digits}f}"


def _rank(value: object) -> str:
    return "-" if value is None else str(value)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("question")
    parser.add_argument("--chunking", default="section", choices=["section", "page_window"])
    parser.add_argument("--search", default="hybrid", choices=list(SEARCH_MODES))
    parser.add_argument("--no-rerank", action="store_true")
    parser.add_argument("--document", help="restrict to one document id")
    parser.add_argument("--no-abstain", action="store_true", help="always call the answer model")
    arguments = parser.parse_args()
    if not arguments.question.strip():
        raise SystemExit('usage: make ask Q="your question"')

    settings = load_settings()
    tuned = load_tuned()
    config = default_config(
        tuned,
        chunking=arguments.chunking,
        search=arguments.search,
        rerank=not arguments.no_rerank,
        document=arguments.document,
        abstain=not arguments.no_abstain,
    )
    with connect(settings.database_url) as connection:
        deps = Deps(
            connection=connection,
            embedder=LlamaEmbedder(settings.embed_url),
            reranker=LlamaReranker(settings.rerank_url),
            answer_model=LlamaAnswerModel(settings.chat_url),
            tuned=tuned,
            titles=load_titles(connection),
        )
        payload = result_payload(ask(arguments.question, config, deps))

    print(f"Q: {payload['question']}")
    print()
    print(textwrap.fill(str(payload["answer"]), width=100, initial_indent="A: ", subsequent_indent="   "))
    print()
    if payload["refused_by"] == "retrieval":
        abstention = payload["abstention"]
        print(
            f"Refused before the model was called: best {abstention['signal']} score "
            f"{_score(abstention['score'])} is below the cut-off {_score(abstention['cutoff'])}."
        )
    elif payload["refused_by"] == "model":
        print("The answer model said the excerpts do not contain the answer.")
    checks = payload["checks"]
    problems = [
        name for name in ("invalid_citations", "no_citation", "only_citations", "refusal_with_citation") if checks[name]
    ]
    print("Checks: " + ("flagged: " + ", ".join(problems) if checks["flagged"] else "passed"))
    print()
    cited = [e for e in payload["excerpts"] if e["cited_as"] is not None and e["cited_as"] in checks["citations"]]
    if cited:
        print("Citations:")
        for excerpt in sorted(cited, key=lambda e: e["cited_as"]):
            pages = (
                f"p. {excerpt['page_start']}"
                if excerpt["page_start"] == excerpt["page_end"]
                else f"pp. {excerpt['page_start']}-{excerpt['page_end']}"
            )
            where = excerpt["section_path"] or deps.titles.get(excerpt["document"], excerpt["document"])
            print(f"  [{excerpt['cited_as']}] {where} ({excerpt['document']}, {pages})")
        print()
    print("Excerpts (rank after the last stage; d = dense, k = keyword, f = fused, r = reranker):")
    for position, excerpt in enumerate(payload["excerpts"], start=1):
        marker = f"[{excerpt['cited_as']}]" if excerpt["cited_as"] is not None else "   "
        where = excerpt["section_path"] or f"{excerpt['document']} (no section: page_window)"
        print(
            f"  {position:>2} {marker} d#{_rank(excerpt['dense_rank'])} {_score(excerpt['dense_score'])}  "
            f"k#{_rank(excerpt['keyword_rank'])} {_score(excerpt['keyword_score'])}  "
            f"f#{_rank(excerpt['fused_rank'])}  r {_score(excerpt['rerank_score'], 2)}  "
            f"p.{excerpt['page_start']}  {where[-90:]}"
        )
    print()
    timings = payload["timings_ms"]
    print("Timings (ms): " + ", ".join(f"{stage} {value:.0f}" for stage, value in timings.items()))


if __name__ == "__main__":
    main()
